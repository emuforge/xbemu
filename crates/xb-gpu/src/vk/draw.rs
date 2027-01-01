//! Graphics draw execution engine, descriptor management, sampler cache, and
//! pipeline builder.
//!
//! Manages:
//! - Descriptor set layouts and pools for both bindless (`uTex2D[]` / `uSmp[]`
//!   / `uTexCube[]` / `uTex3D[]`) and fixed-slot (`[4]` / `[5]`) devices.
//! - Dynamic constant UBO (`set = 1`), framebuffer-fetch / depth-equal input
//!   attachments (`set = 2`), push-constant or `set = 3` push-SSBO fallback,
//!   and `UberCfg` interpreter UBOs.
//! - Sampler deduplication with runtime forced anisotropy override.
//! - Thread-safe [`DrawPipeBuilder`] compiling specialized FF/VSH/PSH and
//!   uber-shader pipelines through [`PipelineCache`] and [`GplCache`].
//! - [`DrawEngine`] state tracking, vertex-input binding (arena or zero-copy
//!   [`GuestRamVk`]), dynamic state updates, strip batching via
//!   [`StripBatcher`], and triangle-fan-to-list expansion on MoltenVK.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicI8, Ordering};

use ash::vk;

use crate::hle::cmd::{
    HLE_DRAW_ATTRS, HLE_DRAW_GUEST_FVF, HLE_DRAW_LIT_DATA, HLE_DRAW_MAX_BIND, HLE_DRAW_NO_UBO,
    HLE_TSS_STAGES, HLE_XCLIP_MAX, HleCmdDraw, HleCmdDrawMore, HleCmdState, HleCmdStatePart,
    HleCmdViewport, HleCmdVsh, hle_draw_ord_xa, hle_draw_soft, hle_draw_tap1,
};
use crate::hle::hash::{FastHashMap, FastHashSet};
use crate::hle::ring::ArenaReader;
use crate::pb::kelvin::{
    PS_C0, PS_C1, PS_FINAL_C0, PS_FINAL_C1, RS_ALPHABLENDENABLE, RS_ALPHAFUNC, RS_ALPHAREF,
    RS_ALPHATESTENABLE, RS_BLENDCOLOR, RS_BLENDOP, RS_COLORWRITEENABLE, RS_CULLMODE, RS_DESTBLEND,
    RS_DITHERENABLE, RS_FOGCOLOR, RS_FOGDENSITY, RS_FOGENABLE, RS_FOGEND, RS_FOGSTART,
    RS_FOGTABLEMODE, RS_FRONTFACE, RS_NV_BACKMODE, RS_NV_FRONTMODE, RS_NV_LINEWIDTH, RS_NV_LOGICOP,
    RS_NV_YUV, RS_POINTSPRITEENABLE, RS_SHADEMODE, RS_SHADOWFUNC, RS_SOLIDOFFSETENABLE,
    RS_SRCBLEND, RS_STENCILENABLE, RS_STENCILFAIL, RS_STENCILFUNC, RS_STENCILMASK, RS_STENCILPASS,
    RS_STENCILREF, RS_STENCILWRITEMASK, RS_STENCILZFAIL, RS_TWOSIDEDLIGHTING, RS_ZENABLE, RS_ZFUNC,
    RS_ZOFFSET, RS_ZSLOPESCALE, RS_ZWRITEENABLE, TSS_ADDRESSU, TSS_ADDRESSV, TSS_ADDRESSW,
    TSS_ALPHAKILL, TSS_BORDERCOLOR, TSS_BUMPENVMAT00, TSS_COLORKEYCOLOR, TSS_COLORKEYOP,
    TSS_COLORSIGN, TSS_MAGFILTER, TSS_MAXANISOTROPY, TSS_MAXMIPLEVEL, TSS_MINFILTER, TSS_MIPFILTER,
    TSS_MIPMAPLODBIAS, TSS_NV_CYLWRAP,
};
use crate::pb::kvfmt::blend_factor_forced_alpha;
use crate::shader::ff::{
    FF_LIGHTS, FF_SPRITE_STAGE, FF_STAGES, FFU_COUNT, FOG_SRC_OFF, FOG_SRC_PLANAR, FOG_SRC_RADIAL,
    FOG_SRC_SPEC_ALPHA, FVF_DIFFUSE, FVF_NORMAL, FVF_POSITION_MASK, FVF_PSIZE, FVF_SPECULAR,
    FVF_TEXCOUNT_MASK, FVF_TEXCOUNT_SHIFT, FVF_XYZRHW, FfPsKey, FfVsKey, TCI_SPHEREMAP, ff_gen_fs,
    ff_gen_vs, ffhw_gen_vs_pts, ffhw_is, fvf_tex_size,
};
use crate::shader::psh::{
    PSH_CONV, PSH_CYLWRAP, PSH_RECT, PSH_RECT4, PSH_ZCUT, PST_BRDF, PST_BUMPENVMAP,
    PST_BUMPENVMAP_LUM, PST_CLIPPLANE, PST_CUBEMAP, PST_DOT_RFLCT_DIFF, PST_DOT_RFLCT_SPEC,
    PST_DOT_RFLCT_SPEC_CONST, PST_DOT_ST, PST_DOT_STR_3D, PST_DOT_STR_CUBE, PST_DOT_ZW,
    PST_DOTPRODUCT, PST_DPNDNT_AR, PST_DPNDNT_GB, PST_NONE, PST_PASSTHRU, PST_PROJECT2D,
    PST_PROJECT3D, PshKey, psh_2d_mix, psh_border_bit, psh_ckey_bits, psh_gen_fs, psh_tex_used,
    psh_tkind_bit,
};
use crate::shader::uber::{
    UBER_BYTES, UBER_FULL, UBER_NONE, UberCfg, UberVsCfg, uber_ff_ok, uber_fs_depth, uber_fs_form,
    uber_gen_fs_empty, uber_gen_fs_with_form, uber_gen_vs, uber_ps_drops, uber_ps_ok, uber_vs_ok,
};
use crate::shader::vsh::{
    VSH_CONSTANTS, VSH_CUR_REGS, VshKey, vsh_fog_table, vsh_gen_vs_pts, vsh_writes_back,
};
use crate::shader::{
    AA_X2_FLAG, AA_Y2_FLAG, DITHER_GLSL, FB_ZEQ16, FB_ZEQ24, FLAT2D_FLAG, HleShaderStage, LODB_MAX,
    LODB_SHIFT, PUSH_CONSTANTS_SIZE, PushConstants, TEX_CONV_MASK, TEX_CONV_SHIFT, TEX_NEAREST,
    TEXEL_EDGE_FLAG, VAT_CMP, VAT_F, VAT_S1, VAT_S32K, VAT_UB_D3D, VAT_UB_OGL, WCUT_F16, WCUT_F24,
    WCUT_INT, WCUT_NONE, vat_count, vat_type,
};
use crate::vk::batch::{BatchStats, StripBatcher};
use crate::vk::compat::CompatRender;
use crate::vk::dev::{DrvCrashTracker, VkDevice};
use crate::vk::gpl::{GplBuildInput, GplCache, GplKeys, GplPartKind, PipeBuildResult};
use crate::vk::guest_ram::{GuestRamVk, MappedBuffer};
use crate::vk::pcache::{GlslCompiler, PipelineCache, PipelineRecipe, xxh64};
use crate::vk::pipeasync::{PipeAsync, PipeJob};
use crate::vk::quirks::{FRAMES_IN_FLIGHT, GpuCaps, GpuQuirks, MAX_IMAGES, MAX_SAMPLERS};
use crate::vk::retire::RetireQueue;
use crate::vk::surf::{ImageSubRange, SURF_ORD_XA, SurfPool, VkSurf, cmd_transition_subrange};
use crate::vk::zread::{BoxDownReq, ZReadEnv, ZReadPass};

/// Number of texture slots per stage in fixed-slot (non-bindless) mode.
pub const FIXED_TEX_SLOTS: u32 = 4;

/// Number of sampler slots in fixed-slot (non-bindless) mode.
pub const FIXED_SMP_SLOTS: u32 = 5;

/// Per-frame dynamic constant ring buffer size (32 MiB per frame in flight).
const DYN_RING_SLOT_BYTES: u64 = 32 << 20;

/// Descriptor sets per pool in fixed-slot (non-bindless) mode.
const FIXED_SETS_PER_POOL: u32 = 1024;

/// Maximum fixed-slot descriptor pools per frame in flight.
const FIXED_MAX_POOLS: usize = 16;

/// Maximum cached self-sampling snapshot images.
const SNAP_MAX: usize = 8;

/// Maximum cached guest-resolution multi-tap downsample copies.
const GCOPY_MAX: usize = 8;

/// Per-frame transient arena copy staging size (32 MiB per frame in flight).
const STAGE_BUF_SLOT_BYTES: u64 = 32 << 20;

// Fixed-function TSS / RS indices (D3D8 5659 indices for non-PSH path).
const RS_RANGEFOGENABLE: usize = 97;
const RS_LIGHTING: usize = 102;
const RS_SPECULARENABLE: usize = 103;
const RS_LOCALVIEWER: usize = 104;
const RS_COLORVERTEX: usize = 105;
const RS_SPECULARMATERIALSOURCE: usize = 110;
const RS_DIFFUSEMATERIALSOURCE: usize = 111;
const RS_AMBIENTMATERIALSOURCE: usize = 112;
const RS_EMISSIVEMATERIALSOURCE: usize = 113;
const RS_POINTSCALEENABLE: usize = 119;
const RS_VERTEXBLEND: usize = 137;
const RS_NORMALIZENORMALS: usize = 142;
const RS_TEXTUREFACTOR: usize = 148;
const TSS_COLOROP: usize = 12;
const TSS_COLORARG0: usize = 13;
const TSS_COLORARG1: usize = 14;
const TSS_COLORARG2: usize = 15;
const TSS_ALPHAOP: usize = 16;
const TSS_ALPHAARG0: usize = 17;
const TSS_ALPHAARG1: usize = 18;
const TSS_ALPHAARG2: usize = 19;
const TSS_RESULTARG: usize = 20;
const TSS_TEXTURETRANSFORMFLAGS: usize = 21;
const TSS_TEXCOORDINDEX: usize = 28;
const FB_SETS_PER_SLOT: u32 = 1024;

/// Deduplication key for Vulkan sampler creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerKey {
    /// Magnification filter (`TSS_MAGFILTER & 7`).
    pub mag_filter: u8,
    /// Minification filter (`TSS_MINFILTER & 7`).
    pub min_filter: u8,
    /// Mipmap filter (`TSS_MIPFILTER & 7`).
    pub mip_filter: u8,
    /// U address mode (`TSS_ADDRESSU & 7`).
    pub addr_u: u8,
    /// V address mode (`TSS_ADDRESSV & 7`).
    pub addr_v: u8,
    /// W address mode (`TSS_ADDRESSW & 7`).
    pub addr_w: u8,
    /// Base mip level (`D3DTSS_MAXMIPLEVEL`, `0..=15`).
    pub max_mip_level: u8,
    /// Border color (`TSS_BORDERCOLOR`, ARGB or D16 depth word).
    pub border_color: u32,
    /// Quantized mip LOD bias (`f32::to_bits`).
    pub lod_bias_bits: u32,
    /// Resolution-scale LOD downward offset in 1/16ths.
    pub lod_down: u16,
    /// `true` when sampling a D16 shadow buffer whose border is a 16-bit depth.
    pub d16: bool,
    /// Game-requested anisotropy when `min_filter == 3`, else `0`.
    pub own_aniso: u8,
    /// Active forced host anisotropy (`0` when suppressed on vector stages, else `1..=16`).
    pub forced_aniso: u8,
    /// `true` when paired with a white-border twin sampler (`caps.border_two`).
    pub border_two: bool,
}

impl Default for SamplerKey {
    fn default() -> Self {
        Self {
            mag_filter: 2,
            min_filter: 2,
            mip_filter: 2,
            addr_u: 1,
            addr_v: 1,
            addr_w: 1,
            max_mip_level: 0,
            border_color: 0,
            lod_bias_bits: 0,
            lod_down: 0,
            d16: false,
            own_aniso: 0,
            forced_aniso: 1,
            border_two: false,
        }
    }
}

/// Complete graphics pipeline cache key.
///
/// Captures shader generation inputs, blend/depth/stencil/rasterization state,
/// attachment formats, and (when `!caps.vids`) vertex input layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipeKey {
    /// Vertex shader program hash (`0` for fixed-function draws).
    pub vsh_hash: u64,
    /// `true` when using programmable vertex shader microcode.
    pub use_vsh: bool,
    /// `true` when using NV2A register combiner pixel shader.
    pub use_psh: bool,
    /// Fixed-function vertex shader key (when `!use_vsh`).
    pub ff_vs: FfVsKey,
    /// Fixed-function pixel shader key (when `!use_psh`).
    pub ff_ps: FfPsKey,
    /// Programmable vertex shader key (when `use_vsh`).
    pub vsh_key: VshKey,
    /// Programmable pixel shader key (when `use_psh`).
    pub psh_key: PshKey,
    /// Color attachment Vulkan format (`UNDEFINED` for depth-only passes).
    pub color_fmt: vk::Format,
    /// Depth-stencil attachment Vulkan format (`UNDEFINED` if none).
    pub depth_fmt: vk::Format,
    /// `true` when `depth_fmt` includes a stencil aspect.
    pub has_stencil: bool,
    /// Vulkan primitive topology.
    pub topology: vk::PrimitiveTopology,
    /// Blend enable flag.
    pub blend_enable: bool,
    /// Source color blend factor (`vk::BlendFactor` raw).
    pub src_blend: u8,
    /// Destination color blend factor (`vk::BlendFactor` raw).
    pub dst_blend: u8,
    /// Blend op (`vk::BlendOp` raw).
    pub blend_op: u8,
    /// Color write mask (4 bits RGBA).
    pub color_write_mask: u8,
    /// Cull mode (`0` none, `1` front, `2` back).
    pub cull_mode: u8,
    /// `true` for counter-clockwise front-face winding (`GL_CCW`).
    pub front_face_ccw: bool,
    /// Polygon fill mode (`0` fill, `1` line, `2` point).
    pub fill_mode: u8,
    /// Wide line width in 1/8-pixel units (`0` = default 1.0 px).
    pub line_width_8: u16,
    /// Static depth bias enable (only non-zero when `!caps.eds2`).
    pub depth_bias_enable: bool,
    /// Depth test enable (zeroed when `caps.eds1`).
    pub depth_test: bool,
    /// Depth write enable (zeroed when `caps.eds1`).
    pub depth_write: bool,
    /// Depth compare op (`vk::CompareOp` raw, zeroed when `caps.eds1`).
    pub depth_op: u8,
    /// Stencil test enable (zeroed when `caps.eds1`).
    pub stencil_enable: bool,
    /// Stencil compare op (`vk::CompareOp` raw, zeroed when `caps.eds1`).
    pub stencil_func: u8,
    /// Stencil fail op (`vk::StencilOp` raw, zeroed when `caps.eds1`).
    pub stencil_fail: u8,
    /// Stencil depth-fail op (`vk::StencilOp` raw, zeroed when `caps.eds1`).
    pub stencil_zfail: u8,
    /// Stencil pass op (`vk::StencilOp` raw, zeroed when `caps.eds1`).
    pub stencil_pass: u8,
    /// Baked vertex attribute descriptors (zeroed when `caps.vids` is true).
    pub vattr: [u32; HLE_DRAW_ATTRS],
    /// Baked vertex binding strides (zeroed when `caps.vids || caps.eds1`).
    pub vstrides: [u16; HLE_DRAW_MAX_BIND],
    /// Number of baked vertex bindings (`0` when `caps.vids` is true).
    pub nbind: u8,
    /// Fixed-function FVF code (zeroed when `caps.vids`).
    pub fvf: u32,
    /// Fixed-function binding 0 stride (zeroed when `caps.vids || caps.eds1`).
    pub fvf_stride: u16,
    /// Immediate-mode 8-vec4 vertex layout flag (false when `caps.vids`).
    pub imm: bool,
    /// Unlit FVF current-diffuse binding 1 flag (false when `caps.vids`).
    pub cur_diffuse: bool,
    /// Hardware color logic op (`0x1500..=0x150F` when `!blend_enable`, else `0`).
    pub logic_op: u16,
    /// Default point size in 1/8 pixels for point primitives (`0..=511`).
    pub psize: u16,
}

impl Default for PipeKey {
    fn default() -> Self {
        Self {
            vsh_hash: 0,
            use_vsh: false,
            use_psh: false,
            ff_vs: FfVsKey::default(),
            ff_ps: FfPsKey::default(),
            vsh_key: VshKey::default(),
            psh_key: PshKey::default(),
            color_fmt: vk::Format::B8G8R8A8_UNORM,
            depth_fmt: vk::Format::UNDEFINED,
            has_stencil: false,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            blend_enable: false,
            src_blend: vk::BlendFactor::ONE.as_raw() as u8,
            dst_blend: vk::BlendFactor::ZERO.as_raw() as u8,
            blend_op: vk::BlendOp::ADD.as_raw() as u8,
            color_write_mask: 0xF,
            cull_mode: 0,
            front_face_ccw: false,
            fill_mode: 0,
            line_width_8: 0,
            depth_bias_enable: false,
            depth_test: false,
            depth_write: false,
            depth_op: vk::CompareOp::LESS_OR_EQUAL.as_raw() as u8,
            stencil_enable: false,
            stencil_func: vk::CompareOp::ALWAYS.as_raw() as u8,
            stencil_fail: vk::StencilOp::KEEP.as_raw() as u8,
            stencil_zfail: vk::StencilOp::KEEP.as_raw() as u8,
            stencil_pass: vk::StencilOp::KEEP.as_raw() as u8,
            vattr: [0; HLE_DRAW_ATTRS],
            vstrides: [0; HLE_DRAW_MAX_BIND],
            nbind: 0,
            fvf: 0,
            fvf_stride: 0,
            imm: false,
            cur_diffuse: false,
            logic_op: 0,
            psize: 0,
        }
    }
}

impl PipeKey {
    /// Serializes this pipeline key deterministically for disk recipes and
    /// background worker threads into a fixed stack buffer without heap
    /// allocation and returns the written prefix.
    #[must_use]
    pub fn serialize_into<'a>(&self, buf: &'a mut [u8; 704]) -> &'a [u8] {
        struct Writer<'b> {
            buf: &'b mut [u8],
            pos: usize,
        }
        impl Writer<'_> {
            #[inline]
            fn u8(&mut self, v: u8) {
                self.buf[self.pos] = v;
                self.pos += 1;
            }
            #[inline]
            fn slice(&mut self, s: &[u8]) {
                let end = self.pos + s.len();
                self.buf[self.pos..end].copy_from_slice(s);
                self.pos = end;
            }
        }
        let mut w = Writer { buf, pos: 0 };

        w.slice(&self.vsh_hash.to_le_bytes());
        w.u8(u8::from(self.use_vsh));
        w.u8(u8::from(self.use_psh));

        // FfVsKey
        w.slice(&self.ff_vs.fvf.to_le_bytes());
        w.slice(&self.ff_vs.texcoord);
        w.slice(&self.ff_vs.texgen);
        w.slice(&self.ff_vs.texxform);
        w.u8(self.ff_vs.ntex);
        w.u8(self.ff_vs.flat);
        w.u8(self.ff_vs.lighting);
        w.u8(self.ff_vs.nlights);
        w.slice(&self.ff_vs.light_type);
        w.u8(self.ff_vs.specular);
        w.u8(self.ff_vs.local_viewer);
        w.u8(self.ff_vs.normalize);
        w.u8(self.ff_vs.colorvertex);
        w.slice(&self.ff_vs.src);
        w.u8(self.ff_vs.blend);
        w.u8(self.ff_vs.blend_mix);
        w.u8(self.ff_vs.fog_src);
        w.u8(self.ff_vs.points);
        w.u8(self.ff_vs.wbuf);
        w.u8(self.ff_vs.cmp_normal);
        w.u8(self.ff_vs.zclamp);

        // FfPsKey
        w.u8(self.ff_ps.nstages);
        w.u8(self.ff_ps.alpha_test);
        w.u8(self.ff_ps.alpha_func);
        w.u8(self.ff_ps.specular);
        w.u8(self.ff_ps.flat);
        w.u8(self.ff_ps.fog);
        w.u8(self.ff_ps.point_sprite);
        w.u8(self.ff_ps.out_bgra);
        w.u8(self.ff_ps.wbuf);
        w.u8(self.ff_ps.sblend);
        w.u8(self.ff_ps.fbfetch);
        w.u8(self.ff_ps.two_d);
        for st in &self.ff_ps.st {
            w.slice(&st.colorop.to_le_bytes());
            w.slice(&st.colorarg0.to_le_bytes());
            w.slice(&st.colorarg1.to_le_bytes());
            w.slice(&st.colorarg2.to_le_bytes());
            w.slice(&st.alphaop.to_le_bytes());
            w.slice(&st.alphaarg0.to_le_bytes());
            w.slice(&st.alphaarg1.to_le_bytes());
            w.slice(&st.alphaarg2.to_le_bytes());
            w.slice(&st.resultarg.to_le_bytes());
            w.u8(st.texture);
            w.u8(st.tex_dim);
            w.u8(st.alpha_kill);
            w.u8(st.unset);
        }

        // VshKey
        w.slice(&self.vsh_key.in_mask.to_le_bytes());
        w.slice(&self.vsh_key.int_mask.to_le_bytes());
        w.slice(&self.vsh_key.cmp_mask.to_le_bytes());
        w.u8(self.vsh_key.flat);
        w.u8(self.vsh_key.spec_off);
        w.u8(self.vsh_key.wbuf);
        w.u8(self.vsh_key.zfree);
        w.u8(self.vsh_key.fog_table);
        w.u8(self.vsh_key.zclamp);
        w.slice(&self.vsh_key.w1_mask.to_le_bytes());

        // PshKey
        for i in 0..8 {
            w.slice(&self.psh_key.rgb_in[i].to_le_bytes());
            w.slice(&self.psh_key.rgb_out[i].to_le_bytes());
            w.slice(&self.psh_key.alpha_in[i].to_le_bytes());
            w.slice(&self.psh_key.alpha_out[i].to_le_bytes());
        }
        w.slice(&self.psh_key.final_abcd.to_le_bytes());
        w.slice(&self.psh_key.final_efg.to_le_bytes());
        w.slice(&self.psh_key.count.to_le_bytes());
        w.slice(&self.psh_key.tex_modes.to_le_bytes());
        w.slice(&self.psh_key.dot_map.to_le_bytes());
        w.slice(&self.psh_key.input_tex.to_le_bytes());
        w.slice(&self.psh_key.compare.to_le_bytes());
        for &ck in &self.psh_key.ckey {
            w.slice(&ck.to_le_bytes());
        }
        w.u8(self.psh_key.alpha_test);
        w.u8(self.psh_key.alpha_func);
        w.u8(self.psh_key.flat);
        w.u8(self.psh_key.fog);
        w.u8(self.psh_key.fog_abs);
        w.u8(self.psh_key.debug);
        w.u8(self.psh_key.point_sprite);
        w.u8(self.psh_key.shadow);
        w.u8(self.psh_key.shadow_fmt);
        w.u8(self.psh_key.out_bgra);
        w.u8(self.psh_key.alpha_kill);
        w.u8(self.psh_key.vol);
        w.u8(self.psh_key.wbuf);
        w.u8(self.psh_key.fbfetch);
        w.u8(self.psh_key.specular);
        w.u8(self.psh_key.sblend);
        w.u8(self.psh_key.two_d);
        w.u8(self.psh_key.dither);
        w.u8(self.psh_key.shadow_col);
        w.u8(self.psh_key.two_side);

        // Fixed pipeline state & attachments
        w.slice(&(self.color_fmt.as_raw() as u32).to_le_bytes());
        w.slice(&(self.depth_fmt.as_raw() as u32).to_le_bytes());
        w.u8(u8::from(self.has_stencil));
        w.slice(&(self.topology.as_raw() as u32).to_le_bytes());
        w.u8(u8::from(self.blend_enable));
        w.u8(self.src_blend);
        w.u8(self.dst_blend);
        w.u8(self.blend_op);
        w.u8(self.color_write_mask);
        w.u8(self.cull_mode);
        w.u8(u8::from(self.front_face_ccw));
        w.u8(self.fill_mode);
        w.slice(&self.line_width_8.to_le_bytes());
        w.u8(u8::from(self.depth_bias_enable));
        w.u8(u8::from(self.depth_test));
        w.u8(u8::from(self.depth_write));
        w.u8(self.depth_op);
        w.u8(u8::from(self.stencil_enable));
        w.u8(self.stencil_func);
        w.u8(self.stencil_fail);
        w.u8(self.stencil_zfail);
        w.u8(self.stencil_pass);
        w.u8(self.nbind);
        w.slice(&self.fvf.to_le_bytes());
        w.slice(&self.fvf_stride.to_le_bytes());
        w.u8(u8::from(self.imm));
        w.u8(u8::from(self.cur_diffuse));
        w.slice(&self.logic_op.to_le_bytes());
        w.slice(&self.psize.to_le_bytes());
        for &a in &self.vattr {
            w.slice(&a.to_le_bytes());
        }
        for &s in &self.vstrides {
            w.slice(&s.to_le_bytes());
        }
        let pos = w.pos;
        &buf[..pos]
    }

    /// Serializes this pipeline key to a canonical little-endian byte vector.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = [0u8; 704];
        self.serialize_into(&mut buf).to_vec()
    }

    /// Deserializes a [`PipeKey`] previously produced by [`Self::to_bytes`].
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let mut cur = ByteCursor::new(bytes);
        let mut k = Self {
            vsh_hash: cur.u64()?,
            use_vsh: cur.bool()?,
            use_psh: cur.bool()?,
            ..Self::default()
        };

        k.ff_vs.fvf = cur.u32()?;
        for x in &mut k.ff_vs.texcoord {
            *x = cur.u8()?;
        }
        for x in &mut k.ff_vs.texgen {
            *x = cur.u8()?;
        }
        for x in &mut k.ff_vs.texxform {
            *x = cur.u8()?;
        }
        k.ff_vs.ntex = cur.u8()?;
        k.ff_vs.flat = cur.u8()?;
        k.ff_vs.lighting = cur.u8()?;
        k.ff_vs.nlights = cur.u8()?;
        for x in &mut k.ff_vs.light_type {
            *x = cur.u8()?;
        }
        k.ff_vs.specular = cur.u8()?;
        k.ff_vs.local_viewer = cur.u8()?;
        k.ff_vs.normalize = cur.u8()?;
        k.ff_vs.colorvertex = cur.u8()?;
        for x in &mut k.ff_vs.src {
            *x = cur.u8()?;
        }
        k.ff_vs.blend = cur.u8()?;
        k.ff_vs.blend_mix = cur.u8()?;
        k.ff_vs.fog_src = cur.u8()?;
        k.ff_vs.points = cur.u8()?;
        k.ff_vs.wbuf = cur.u8()?;
        k.ff_vs.cmp_normal = cur.u8()?;
        k.ff_vs.zclamp = cur.u8()?;

        k.ff_ps.nstages = cur.u8()?;
        k.ff_ps.alpha_test = cur.u8()?;
        k.ff_ps.alpha_func = cur.u8()?;
        k.ff_ps.specular = cur.u8()?;
        k.ff_ps.flat = cur.u8()?;
        k.ff_ps.fog = cur.u8()?;
        k.ff_ps.point_sprite = cur.u8()?;
        k.ff_ps.out_bgra = cur.u8()?;
        k.ff_ps.wbuf = cur.u8()?;
        k.ff_ps.sblend = cur.u8()?;
        k.ff_ps.fbfetch = cur.u8()?;
        k.ff_ps.two_d = cur.u8()?;
        for st in &mut k.ff_ps.st {
            st.colorop = cur.u32()?;
            st.colorarg0 = cur.u32()?;
            st.colorarg1 = cur.u32()?;
            st.colorarg2 = cur.u32()?;
            st.alphaop = cur.u32()?;
            st.alphaarg0 = cur.u32()?;
            st.alphaarg1 = cur.u32()?;
            st.alphaarg2 = cur.u32()?;
            st.resultarg = cur.u32()?;
            st.texture = cur.u8()?;
            st.tex_dim = cur.u8()?;
            st.alpha_kill = cur.u8()?;
            st.unset = cur.u8()?;
        }

        k.vsh_key.in_mask = cur.u32()?;
        k.vsh_key.int_mask = cur.u16()?;
        k.vsh_key.cmp_mask = cur.u16()?;
        k.vsh_key.flat = cur.u8()?;
        k.vsh_key.spec_off = cur.u8()?;
        k.vsh_key.wbuf = cur.u8()?;
        k.vsh_key.zfree = cur.u8()?;
        k.vsh_key.fog_table = cur.u8()?;
        k.vsh_key.zclamp = cur.u8()?;
        k.vsh_key.w1_mask = cur.u16()?;

        for i in 0..8 {
            k.psh_key.rgb_in[i] = cur.u32()?;
            k.psh_key.rgb_out[i] = cur.u32()?;
            k.psh_key.alpha_in[i] = cur.u32()?;
            k.psh_key.alpha_out[i] = cur.u32()?;
        }
        k.psh_key.final_abcd = cur.u32()?;
        k.psh_key.final_efg = cur.u32()?;
        k.psh_key.count = cur.u32()?;
        k.psh_key.tex_modes = cur.u32()?;
        k.psh_key.dot_map = cur.u32()?;
        k.psh_key.input_tex = cur.u32()?;
        k.psh_key.compare = cur.u32()?;
        for ck in &mut k.psh_key.ckey {
            *ck = cur.u32()?;
        }
        k.psh_key.alpha_test = cur.u8()?;
        k.psh_key.alpha_func = cur.u8()?;
        k.psh_key.flat = cur.u8()?;
        k.psh_key.fog = cur.u8()?;
        k.psh_key.fog_abs = cur.u8()?;
        k.psh_key.debug = cur.u8()?;
        k.psh_key.point_sprite = cur.u8()?;
        k.psh_key.shadow = cur.u8()?;
        k.psh_key.shadow_fmt = cur.u8()?;
        k.psh_key.out_bgra = cur.u8()?;
        k.psh_key.alpha_kill = cur.u8()?;
        k.psh_key.vol = cur.u8()?;
        k.psh_key.wbuf = cur.u8()?;
        k.psh_key.fbfetch = cur.u8()?;
        k.psh_key.specular = cur.u8()?;
        k.psh_key.sblend = cur.u8()?;
        k.psh_key.two_d = cur.u8()?;
        k.psh_key.dither = cur.u8()?;
        k.psh_key.shadow_col = cur.u8()?;
        k.psh_key.two_side = cur.u8()?;

        k.color_fmt = vk::Format::from_raw(cur.u32()? as i32);
        k.depth_fmt = vk::Format::from_raw(cur.u32()? as i32);
        k.has_stencil = cur.bool()?;
        k.topology = vk::PrimitiveTopology::from_raw(cur.u32()? as i32);
        k.blend_enable = cur.bool()?;
        k.src_blend = cur.u8()?;
        k.dst_blend = cur.u8()?;
        k.blend_op = cur.u8()?;
        k.color_write_mask = cur.u8()?;
        k.cull_mode = cur.u8()?;
        k.front_face_ccw = cur.bool()?;
        k.fill_mode = cur.u8()?;
        k.line_width_8 = cur.u16()?;
        k.depth_bias_enable = cur.bool()?;
        k.depth_test = cur.bool()?;
        k.depth_write = cur.bool()?;
        k.depth_op = cur.u8()?;
        k.stencil_enable = cur.bool()?;
        k.stencil_func = cur.u8()?;
        k.stencil_fail = cur.u8()?;
        k.stencil_zfail = cur.u8()?;
        k.stencil_pass = cur.u8()?;
        k.nbind = cur.u8()?;
        k.fvf = cur.u32()?;
        k.fvf_stride = cur.u16()?;
        k.imm = cur.bool()?;
        k.cur_diffuse = cur.bool()?;
        k.logic_op = cur.u16()?;
        k.psize = cur.u16()?;
        for a in &mut k.vattr {
            *a = cur.u32()?;
        }
        for s in &mut k.vstrides {
            *s = cur.u16()?;
        }
        Some(k)
    }

    /// Computes the 64-bit XXH64 hash of this key's serialized bytes.
    #[must_use]
    pub fn key_hash(&self) -> u64 {
        xxh64(&self.to_bytes(), 0x5842_504B)
    }
}

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        if end > self.data.len() {
            return None;
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Some(s)
    }

    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    fn bool(&mut self) -> Option<bool> {
        Some(self.u8()? != 0)
    }

    fn u16(&mut self) -> Option<u16> {
        let s = self.take(2)?;
        Some(u16::from_le_bytes([s[0], s[1]]))
    }

    fn u32(&mut self) -> Option<u32> {
        let s = self.take(4)?;
        Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn u64(&mut self) -> Option<u64> {
        let s = self.take(8)?;
        Some(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
    }
}

/// Maps an NV2A vertex attribute format byte to a Vulkan vertex buffer format
/// without probing physical device format properties (used in unit tests).
#[must_use]
pub const fn nv2a_vattr_vk_format(fmt_byte: u8, caps: &GpuCaps) -> vk::Format {
    let ty = vat_type(fmt_byte);
    let n = vat_count(fmt_byte);
    if n == 0 || n > 4 {
        return vk::Format::UNDEFINED;
    }
    match (ty, n) {
        (VAT_F, 1) => vk::Format::R32_SFLOAT,
        (VAT_F, 2) => vk::Format::R32G32_SFLOAT,
        (VAT_F, 3) => vk::Format::R32G32B32_SFLOAT,
        (VAT_F, 4) => vk::Format::R32G32B32A32_SFLOAT,
        (VAT_UB_D3D, 4) => vk::Format::B8G8R8A8_UNORM,
        (VAT_UB_D3D | VAT_UB_OGL, 1) => vk::Format::R8_UNORM,
        (VAT_UB_D3D | VAT_UB_OGL, 2) => vk::Format::R8G8_UNORM,
        (VAT_UB_D3D | VAT_UB_OGL, 3) => {
            if caps.vfmt3 {
                vk::Format::R8G8B8_UNORM
            } else {
                vk::Format::R8G8B8A8_UNORM
            }
        }
        (VAT_UB_OGL, 4) => vk::Format::R8G8B8A8_UNORM,
        (VAT_S1, 1) => vk::Format::R16_SNORM,
        (VAT_S1, 2) => vk::Format::R16G16_SNORM,
        (VAT_S1, 3) => {
            if caps.vfmt3 {
                vk::Format::R16G16B16_SNORM
            } else {
                vk::Format::R16G16B16A16_SNORM
            }
        }
        (VAT_S1, 4) => vk::Format::R16G16B16A16_SNORM,
        (VAT_S32K, 1) => {
            if caps.sscaled {
                vk::Format::R16_SSCALED
            } else {
                vk::Format::R16_SINT
            }
        }
        (VAT_S32K, 2) => {
            if caps.sscaled {
                vk::Format::R16G16_SSCALED
            } else {
                vk::Format::R16G16_SINT
            }
        }
        (VAT_S32K, 3) => {
            if caps.sscaled {
                if caps.vfmt3 {
                    vk::Format::R16G16B16_SSCALED
                } else {
                    vk::Format::R16G16B16A16_SSCALED
                }
            } else if caps.vfmt3 {
                vk::Format::R16G16B16_SINT
            } else {
                vk::Format::R16G16B16A16_SINT
            }
        }
        (VAT_S32K, 4) => {
            if caps.sscaled {
                vk::Format::R16G16B16A16_SSCALED
            } else {
                vk::Format::R16G16B16A16_SINT
            }
        }
        (VAT_CMP, _) => vk::Format::R16G16_UINT,
        _ => vk::Format::UNDEFINED,
    }
}

/// Injects ordered Bayer dithering into generated fragment shader GLSL for
/// 16-bit render targets (`mode == 1`: R5G6B5, `mode == 2`: 555).
fn dither_text(src: &str, mode: u8) -> Option<String> {
    let main_pos = src.find("void main()")?;
    let end_pos = src.rfind('}')?;
    if end_pos < main_pos {
        return None;
    }
    let call = if mode == 1 {
        "  oColor.rgb = nvdither(oColor.rgb, vec3(1.0 / 31.0, 1.0 / 63.0, 1.0 / 31.0));\n"
    } else {
        "  oColor.rgb = nvdither(oColor.rgb, vec3(1.0 / 31.0));\n"
    };
    let mut out = String::with_capacity(src.len() + DITHER_GLSL.len() + call.len());
    out.push_str(&src[..main_pos]);
    out.push_str(DITHER_GLSL);
    out.push_str(&src[main_pos..end_pos]);
    out.push_str(call);
    out.push_str(&src[end_pos..]);
    Some(out)
}

/// Appends cylinder-wrap varying outputs (`vCyl0..3` at locations 24..27) to a
/// generated vertex shader by renaming its `main()` to `xbmn()`.
fn cylwrap_text(vs_src: &str, input_tex: u32) -> Option<String> {
    use std::fmt::Write as _;
    let pos = vs_src.find("void main()")?;
    let mut out = String::with_capacity(vs_src.len() + 512);
    out.push_str(&vs_src[..pos]);
    out.push_str("void xbmn()");
    out.push_str(&vs_src[pos + "void main()".len()..]);
    for s in 0..4u32 {
        if ((input_tex >> (22 + 2 * s)) & 3) != 0 {
            let _ = writeln!(out, "layout(location = {}) out vec4 vCyl{s};", 24 + s);
        }
    }
    out.push_str("void main() {\n  xbmn();\n");
    for s in 0..4u32 {
        if ((input_tex >> (22 + 2 * s)) & 3) != 0 {
            let _ = writeln!(out, "  vCyl{s} = vec4(fract(vTex{s}.xy), fract(vTex{s}.xy + 0.5));");
        }
    }
    out.push_str("}\n");
    Some(out)
}

/// Converts a command primitive topology to `(vk::PrimitiveTopology,
/// expand_fan_to_list)`.
///
/// On MoltenVK (`GpuQuirks::TRIANGLE_FANS_AS_LISTS`), `TRIANGLE_FAN` is
/// converted to `TRIANGLE_LIST` with fan-to-list index expansion.
#[must_use]
pub const fn resolve_topology(raw_prim: u32, quirks: GpuQuirks) -> (vk::PrimitiveTopology, bool) {
    let topo = vk::PrimitiveTopology::from_raw(raw_prim as i32);
    if topo.as_raw() == vk::PrimitiveTopology::TRIANGLE_FAN.as_raw()
        && quirks.contains(GpuQuirks::TRIANGLE_FANS_AS_LISTS)
    {
        (vk::PrimitiveTopology::TRIANGLE_LIST, true)
    } else {
        (topo, false)
    }
}

/// Translates an NV2A / OpenGL Kelvin blend factor to [`vk::BlendFactor`].
#[must_use]
pub const fn d3d_blend_factor(v: u32) -> vk::BlendFactor {
    match v {
        0 => vk::BlendFactor::ZERO,
        1 => vk::BlendFactor::ONE,
        0x0300 => vk::BlendFactor::SRC_COLOR,
        0x0301 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        0x0302 => vk::BlendFactor::SRC_ALPHA,
        0x0303 => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        0x0304 => vk::BlendFactor::DST_ALPHA,
        0x0305 => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        0x0306 => vk::BlendFactor::DST_COLOR,
        0x0307 => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        0x0308 => vk::BlendFactor::SRC_ALPHA_SATURATE,
        0x8001 => vk::BlendFactor::CONSTANT_COLOR,
        0x8002 => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        0x8003 => vk::BlendFactor::CONSTANT_ALPHA,
        0x8004 => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        _ => vk::BlendFactor::ONE,
    }
}

/// Translates an NV2A / OpenGL Kelvin blend equation to [`vk::BlendOp`].
#[must_use]
pub const fn d3d_blend_op(v: u32) -> vk::BlendOp {
    match v {
        0x800A => vk::BlendOp::SUBTRACT,
        0x800B | 0xF005 => vk::BlendOp::REVERSE_SUBTRACT,
        0x8007 => vk::BlendOp::MIN,
        0x8008 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
    }
}

/// Translates an NV2A / OpenGL Kelvin comparison function (`0x0200..=0x0207`) to
/// [`vk::CompareOp`].
#[must_use]
pub const fn d3d_compare_op(v: u32) -> vk::CompareOp {
    match v {
        0x0200 => vk::CompareOp::NEVER,
        0x0201 => vk::CompareOp::LESS,
        0x0202 => vk::CompareOp::EQUAL,
        0x0203 => vk::CompareOp::LESS_OR_EQUAL,
        0x0204 => vk::CompareOp::GREATER,
        0x0205 => vk::CompareOp::NOT_EQUAL,
        0x0206 => vk::CompareOp::GREATER_OR_EQUAL,
        _ => vk::CompareOp::ALWAYS,
    }
}

/// Translates an NV2A / OpenGL Kelvin stencil operation to [`vk::StencilOp`].
#[must_use]
pub const fn d3d_stencil_op(v: u32) -> vk::StencilOp {
    match v {
        0 => vk::StencilOp::ZERO,
        0x1E01 => vk::StencilOp::REPLACE,
        0x1E02 => vk::StencilOp::INCREMENT_AND_CLAMP,
        0x1E03 => vk::StencilOp::DECREMENT_AND_CLAMP,
        0x150A => vk::StencilOp::INVERT,
        0x8507 => vk::StencilOp::INCREMENT_AND_WRAP,
        0x8508 => vk::StencilOp::DECREMENT_AND_WRAP,
        _ => vk::StencilOp::KEEP,
    }
}

/// Decodes NV2A `SET_COLOR_MASK` (`0x0358`) byte-lane flags (`A<<24 | R<<16 |
/// G<<8 | B`) into Vulkan `VkColorComponentFlags` bits (`R=1, G=2, B=4, A=8`).
#[must_use]
pub const fn nv2a_color_write_mask(v: u32) -> u8 {
    let mut m = 0u8;
    if (v & 0x00FF_0000) != 0 {
        m |= vk::ColorComponentFlags::R.as_raw() as u8;
    }
    if (v & 0x0000_FF00) != 0 {
        m |= vk::ColorComponentFlags::G.as_raw() as u8;
    }
    if (v & 0x0000_00FF) != 0 {
        m |= vk::ColorComponentFlags::B.as_raw() as u8;
    }
    if (v & 0xFF00_0000) != 0 {
        m |= vk::ColorComponentFlags::A.as_raw() as u8;
    }
    m
}

/// Translates a D3D8 `D3DTADDRESS` (`1..=4`) to [`vk::SamplerAddressMode`].
#[must_use]
pub const fn d3d_address_mode(v: u8) -> vk::SamplerAddressMode {
    match v {
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        3 | 5 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        _ => vk::SamplerAddressMode::REPEAT,
    }
}

/// Shared, immutable Vulkan descriptor/pipeline layouts and thread-safe
/// pipeline builder used by both [`DrawEngine`] and [`PipeAsync`] workers.
pub struct DrawPipeBuilder {
    dev: Arc<VkDevice>,
    vfmt_cache: [AtomicI8; 256],
    /// Set 0 layout (`uTex2D`, `uSmp`, `uTexCube`, `uTex3D`).
    pub set0_layout: vk::DescriptorSetLayout,
    /// Set 1 layout (`VshConst` / `FfConst` dynamic UBO).
    pub set1_layout: vk::DescriptorSetLayout,
    /// Set 2 layout (`uFb`, `uZ` input attachments).
    pub set2_layout: vk::DescriptorSetLayout,
    /// Optional Set 3 layout (`Push` dynamic SSBO when `!caps.push`).
    pub set3_push_layout: vk::DescriptorSetLayout,
    /// `UberCfg` dynamic UBO layout (`set = 3` if `caps.push`, else `set = 4`).
    pub uber_set_layout: vk::DescriptorSetLayout,
    /// Descriptor set index of `UberCfg`.
    pub uber_set_index: u32,
    /// Pipeline layout for specialized FF / VSH / PSH pipelines.
    pub pipe_layout: vk::PipelineLayout,
    /// Pipeline layout for uber-shader stand-in pipelines.
    pub uber_layout: vk::PipelineLayout,
}

impl DrawPipeBuilder {
    /// Creates all descriptor set layouts and pipeline layouts on `dev`.
    pub fn new(dev: Arc<VkDevice>) -> Result<Self, vk::Result> {
        let caps = dev.caps();
        let d = dev.device();

        // Set 0: bindless or fixed-slot textures & samplers.
        let (tex_cnt, smp_cnt) = if caps.bindless {
            (MAX_IMAGES, if caps.border_two { 2 * MAX_SAMPLERS } else { MAX_SAMPLERS })
        } else {
            (FIXED_TEX_SLOTS, FIXED_SMP_SLOTS)
        };
        let s0_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(tex_cnt)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(smp_cnt)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(tex_cnt)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(tex_cnt)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let bindless_flags = [vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
            | vk::DescriptorBindingFlags::PARTIALLY_BOUND; 4];
        let mut s0_flags_ci =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&bindless_flags);
        let mut s0_ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&s0_bindings);
        if caps.bindless {
            s0_ci = s0_ci
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .push_next(&mut s0_flags_ci);
        }
        // SAFETY: Valid descriptor set layout create info on `dev`.
        let set0_layout = unsafe { d.create_descriptor_set_layout(&s0_ci, None) }?;

        // Set 1: dynamic UBO for shader constants.
        let s1_bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)];
        let s1_ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&s1_bindings);
        // SAFETY: Valid descriptor set layout create info on `dev`.
        let set1_layout = match unsafe { d.create_descriptor_set_layout(&s1_ci, None) } {
            Ok(l) => l,
            Err(e) => {
                // SAFETY: Cleanup partial layout.
                unsafe { d.destroy_descriptor_set_layout(set0_layout, None) };
                return Err(e);
            }
        };

        // Set 2: input attachments (`uFb`, `uZ`).
        let s2_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::INPUT_ATTACHMENT)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::INPUT_ATTACHMENT)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let s2_flags = if caps.push_desc && !dev.quirks().contains(GpuQuirks::NO_PUSH_DESC) {
            vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR
        } else {
            vk::DescriptorSetLayoutCreateFlags::empty()
        };
        let s2_ci =
            vk::DescriptorSetLayoutCreateInfo::default().flags(s2_flags).bindings(&s2_bindings);
        // SAFETY: Valid descriptor set layout create info on `dev`.
        let set2_layout = match unsafe { d.create_descriptor_set_layout(&s2_ci, None) } {
            Ok(l) => l,
            Err(e) => {
                // SAFETY: Cleanup partial layouts.
                unsafe {
                    d.destroy_descriptor_set_layout(set1_layout, None);
                    d.destroy_descriptor_set_layout(set0_layout, None);
                }
                return Err(e);
            }
        };

        // Set 3 (optional): dynamic SSBO push-constant substitute when `!caps.push`.
        let set3_push_layout = if !caps.push {
            let s3_bindings = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)];
            let s3_ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&s3_bindings);
            // SAFETY: Valid descriptor set layout create info on `dev`.
            match unsafe { d.create_descriptor_set_layout(&s3_ci, None) } {
                Ok(l) => l,
                Err(e) => {
                    // SAFETY: Cleanup partial layouts.
                    unsafe {
                        d.destroy_descriptor_set_layout(set2_layout, None);
                        d.destroy_descriptor_set_layout(set1_layout, None);
                        d.destroy_descriptor_set_layout(set0_layout, None);
                    }
                    return Err(e);
                }
            }
        } else {
            vk::DescriptorSetLayout::null()
        };

        // UberCfg set layout (set 3 if `caps.push`, else set 4).
        let uber_set_index = if caps.push { 3 } else { 4 };
        let ub_bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)];
        let ub_ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&ub_bindings);
        // SAFETY: Valid descriptor set layout create info on `dev`.
        let uber_set_layout = match unsafe { d.create_descriptor_set_layout(&ub_ci, None) } {
            Ok(l) => l,
            Err(e) => {
                // SAFETY: Cleanup partial layouts.
                unsafe {
                    if set3_push_layout != vk::DescriptorSetLayout::null() {
                        d.destroy_descriptor_set_layout(set3_push_layout, None);
                    }
                    d.destroy_descriptor_set_layout(set2_layout, None);
                    d.destroy_descriptor_set_layout(set1_layout, None);
                    d.destroy_descriptor_set_layout(set0_layout, None);
                }
                return Err(e);
            }
        };

        let pc_range = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: PUSH_CONSTANTS_SIZE as u32,
        }];
        let mut base_sets = vec![set0_layout, set1_layout, set2_layout];
        if set3_push_layout != vk::DescriptorSetLayout::null() {
            base_sets.push(set3_push_layout);
        }
        let mut pl_ci = vk::PipelineLayoutCreateInfo::default().set_layouts(&base_sets);
        if caps.push {
            pl_ci = pl_ci.push_constant_ranges(&pc_range);
        }
        // SAFETY: Valid pipeline layout create info on `dev`.
        let pipe_layout = unsafe { d.create_pipeline_layout(&pl_ci, None) }?;

        let mut uber_sets = base_sets;
        uber_sets.push(uber_set_layout);
        let mut upl_ci = vk::PipelineLayoutCreateInfo::default().set_layouts(&uber_sets);
        if caps.push {
            upl_ci = upl_ci.push_constant_ranges(&pc_range);
        }
        // SAFETY: Valid pipeline layout create info on `dev`.
        let uber_layout = match unsafe { d.create_pipeline_layout(&upl_ci, None) } {
            Ok(l) => l,
            Err(e) => {
                // SAFETY: Cleanup partial layout.
                unsafe { d.destroy_pipeline_layout(pipe_layout, None) };
                return Err(e);
            }
        };

        Ok(Self {
            dev,
            vfmt_cache: [const { AtomicI8::new(0) }; 256],
            set0_layout,
            set1_layout,
            set2_layout,
            set3_push_layout,
            uber_set_layout,
            uber_set_index,
            pipe_layout,
            uber_layout,
        })
    }

    /// Probes physical-device vertex-buffer support for `f`, falling back to
    /// 4-component `wide` when unsupported (and honoring `!caps.vfmt3`).
    #[must_use]
    pub fn probe_vfmt(&self, f: vk::Format, wide: vk::Format) -> vk::Format {
        for cand in [f, wide] {
            let raw = cand.as_raw();
            if cand == vk::Format::UNDEFINED || !(0..256).contains(&raw) {
                continue;
            }
            let idx = raw as usize;
            let mut st = self.vfmt_cache[idx].load(Ordering::Relaxed);
            if st == 0 {
                // SAFETY: `self.dev.instance()` and `self.dev.physical()` are valid.
                let fp = unsafe {
                    self.dev
                        .instance()
                        .get_physical_device_format_properties(self.dev.physical(), cand)
                };
                st = if fp.buffer_features.contains(vk::FormatFeatureFlags::VERTEX_BUFFER) {
                    1
                } else {
                    -1
                };
                if !self.dev.caps().vfmt3
                    && matches!(
                        cand,
                        vk::Format::R8G8B8_UNORM
                            | vk::Format::R16G16B16_SNORM
                            | vk::Format::R16G16B16_SINT
                            | vk::Format::R16G16B16_SSCALED
                    )
                {
                    st = -1;
                }
                self.vfmt_cache[idx].store(st, Ordering::Relaxed);
            }
            if st > 0 {
                return cand;
            }
        }
        vk::Format::UNDEFINED
    }

    /// Maps an NV2A vertex attribute format byte to `(vk::Format, kind, w1)`
    /// using actual physical device format probing (`kind`: `0` float, `1`
    /// signed integer for VSH `VAT_S32K`, `2` packed `VAT_CMP`).
    #[must_use]
    pub fn vat_format(&self, fmt_byte: u8, prog: bool) -> (vk::Format, u8, bool) {
        const F: [vk::Format; 4] = [
            vk::Format::R32_SFLOAT,
            vk::Format::R32G32_SFLOAT,
            vk::Format::R32G32B32_SFLOAT,
            vk::Format::R32G32B32A32_SFLOAT,
        ];
        const UB: [vk::Format; 4] = [
            vk::Format::R8_UNORM,
            vk::Format::R8G8_UNORM,
            vk::Format::R8G8B8_UNORM,
            vk::Format::R8G8B8A8_UNORM,
        ];
        const S1: [vk::Format; 4] = [
            vk::Format::R16_SNORM,
            vk::Format::R16G16_SNORM,
            vk::Format::R16G16B16_SNORM,
            vk::Format::R16G16B16A16_SNORM,
        ];
        const SI: [vk::Format; 4] = [
            vk::Format::R16_SINT,
            vk::Format::R16G16_SINT,
            vk::Format::R16G16B16_SINT,
            vk::Format::R16G16B16A16_SINT,
        ];
        const SS: [vk::Format; 4] = [
            vk::Format::R16_SSCALED,
            vk::Format::R16G16_SSCALED,
            vk::Format::R16G16B16_SSCALED,
            vk::Format::R16G16B16A16_SSCALED,
        ];
        let n = vat_count(fmt_byte);
        if n == 0 || n > 4 {
            return (vk::Format::UNDEFINED, 0, false);
        }
        let i = (n - 1) as usize;
        match vat_type(fmt_byte) {
            VAT_F => (self.probe_vfmt(F[i], vk::Format::UNDEFINED), 0, false),
            VAT_UB_D3D if n == 4 => {
                (self.probe_vfmt(vk::Format::B8G8R8A8_UNORM, vk::Format::UNDEFINED), 0, false)
            }
            VAT_UB_D3D | VAT_UB_OGL => {
                let r = self.probe_vfmt(UB[i], UB[3]);
                (r, 0, n == 3 && r == UB[3])
            }
            VAT_S1 => {
                let r = self.probe_vfmt(S1[i], S1[3]);
                (r, 0, n == 3 && r == S1[3])
            }
            VAT_S32K => {
                if prog {
                    let r = self.probe_vfmt(SI[i], SI[3]);
                    (r, 1, n == 3 && r == SI[3])
                } else {
                    let r = self.probe_vfmt(SS[i], SS[3]);
                    (r, 0, n == 3 && r == SS[3])
                }
            }
            VAT_CMP => (self.probe_vfmt(vk::Format::R16G16_UINT, vk::Format::UNDEFINED), 2, false),
            _ => (vk::Format::UNDEFINED, 0, false),
        }
    }

    /// Maps an integer vertex format to its scaled float counterpart for the
    /// uber vertex shader (which reads every attribute as `vec4`).
    #[must_use]
    pub fn uber_vfmt(&self, f: vk::Format) -> vk::Format {
        let r = match f {
            vk::Format::R16_SINT => vk::Format::R16_SSCALED,
            vk::Format::R16G16_SINT => vk::Format::R16G16_SSCALED,
            vk::Format::R16G16B16_SINT => vk::Format::R16G16B16_SSCALED,
            vk::Format::R16G16B16A16_SINT => vk::Format::R16G16B16A16_SSCALED,
            vk::Format::R16G16_UINT => vk::Format::R16G16_USCALED,
            _ => return f,
        };
        self.probe_vfmt(r, vk::Format::UNDEFINED)
    }

    /// Returns `true` when every attribute in `attrs` has a scaled float form
    /// supported by the device and a binding slot remains for missing uber
    /// locations.
    #[must_use]
    pub fn uber_vi_ok(
        &self,
        draw: &HleCmdDraw,
        attrs: &[vk::VertexInputAttributeDescription2EXT<'_>],
    ) -> bool {
        let used_binds = if draw.nbind != 0 { draw.nbind as usize } else { 2 };
        if used_binds >= HLE_DRAW_MAX_BIND {
            return false;
        }
        if draw.nbind != 0 {
            for a in attrs {
                if self.uber_vfmt(a.format) == vk::Format::UNDEFINED {
                    return false;
                }
            }
        }
        true
    }

    /// Builds and validates declaration vertex attributes for `draw.nbind > 0`
    /// into a stack-allocated [`DeclAttrs`] without heap allocation. Returns
    /// `Err(())` when an FF declaration references an unsupported format or
    /// out-of-range binding (matching the drop rule for invalid FF draws).
    pub fn decl_attrs(&self, draw: &HleCmdDraw, prog: bool) -> Result<DeclAttrs, ()> {
        let mut out = DeclAttrs::default();
        for (loc, &packed) in draw.attr.iter().enumerate() {
            let fmt_byte = (packed & 0xFF) as u8;
            if vat_count(fmt_byte) == 0 {
                continue;
            }
            let (mut f, kind, w1) = self.vat_format(fmt_byte, prog);
            if !prog && kind == 2 && loc != 1 {
                f = vk::Format::UNDEFINED;
            }
            let binding = (packed >> 8) & 0xFF;
            if f == vk::Format::UNDEFINED || binding >= draw.nbind {
                if !prog {
                    return Err(());
                }
                continue;
            }
            out.attrs[out.len] = vk::VertexInputAttributeDescription2EXT::default()
                .location(loc as u32)
                .binding(binding)
                .format(f)
                .offset(packed >> 16);
            out.len += 1;
            out.in_mask |= 1u32 << loc;
            if kind == 1 {
                out.int_mask |= 1u16 << loc;
            } else if kind == 2 {
                out.cmp_mask |= 1u16 << loc;
            }
            if w1 {
                out.w1_mask |= 1u16 << loc;
            }
        }
        Ok(out)
    }
}

/// Shared environment passed to [`DrawPipeBuilder`] compilation methods.
pub struct PipeBuildEnv<'a> {
    /// Vulkan 1.1 compatibility helper.
    pub compat: &'a CompatRender,
    /// On-disk SPIR-V & pipeline cache.
    pub pcache: &'a PipelineCache,
    /// Optional graphics pipeline library cache.
    pub gpl: Option<&'a GplCache>,
    /// GLSL-to-SPIR-V compiler.
    pub compiler: &'a dyn GlslCompiler,
}

impl DrawPipeBuilder {
    /// Generates GLSL, compiles/loads SPIR-V, and builds a specialized
    /// `VkPipeline` from serialized `key_bytes` and optional `vsh_tokens`.
    ///
    /// Thread-safe: safe to invoke concurrently from [`PipeAsync`] worker
    /// threads and startup prebuild threads.
    #[must_use]
    pub fn build_specialized(
        &self,
        env: &PipeBuildEnv<'_>,
        key_bytes: &[u8],
        vsh_tokens: &[u32],
        cache_only: bool,
    ) -> (PipeBuildResult, vk::Pipeline) {
        let Some(key) = PipeKey::from_bytes(key_bytes) else {
            return (PipeBuildResult::Failed, vk::Pipeline::null());
        };
        let key_hash = xxh64(key_bytes, 0x5842_504B);
        if self.dev.drv_crash().is_pipe_blocked(key_hash) {
            return (PipeBuildResult::Failed, vk::Pipeline::null());
        }

        let opts = self.dev.caps().shader_gen_opts(self.dev.quirks());

        // Generate vertex and fragment GLSL source.
        let pts = if key.topology == vk::PrimitiveTopology::POINT_LIST {
            i32::from(key.psize)
        } else if key.fill_mode == 2 {
            0
        } else {
            -1
        };
        let mut vs_src = if key.use_vsh {
            let slots: Vec<[u32; 4]> = vsh_tokens.as_chunks::<4>().0.to_vec();
            let generated = if ffhw_is(&slots) {
                ffhw_gen_vs_pts(&slots, &key.vsh_key, pts >= 0, opts)
            } else {
                vsh_gen_vs_pts(&slots, &key.vsh_key, pts, opts)
            };
            match generated {
                Some(src) => src,
                None => return (PipeBuildResult::Failed, vk::Pipeline::null()),
            }
        } else {
            ff_gen_vs(&key.ff_vs, opts)
        };

        let mut fs_src = if key.use_psh {
            psh_gen_fs(&key.psh_key, opts).glsl
        } else {
            ff_gen_fs(&key.ff_ps, opts)
        };
        if key.use_psh && (key.psh_key.input_tex & PSH_CYLWRAP) != 0 {
            let Some(wrapped) = cylwrap_text(&vs_src, key.psh_key.input_tex) else {
                return (PipeBuildResult::Failed, vk::Pipeline::null());
            };
            vs_src = wrapped;
        }
        if key.psh_key.dither != 0 {
            let Some(dithered) = dither_text(&fs_src, key.psh_key.dither) else {
                return (PipeBuildResult::Failed, vk::Pipeline::null());
            };
            fs_src = dithered;
        }
        // Draws writing no color and neither discarding nor writing fragment
        // depth use an empty fragment shader (avoids Intel color-mask-0 leaks).
        if (key.color_write_mask == 0 || key.color_fmt == vk::Format::UNDEFINED)
            && !fs_src.contains("discard")
            && !fs_src.contains("gl_FragDepth")
        {
            fs_src = "#version 450\nvoid main() {}\n".to_owned();
        }

        self.compile_and_create_pipeline(CompilePipeArgs {
            compat: env.compat,
            pcache: env.pcache,
            gpl: env.gpl,
            compiler: env.compiler,
            key: &key,
            key_hash,
            vs_src: &vs_src,
            fs_src: &fs_src,
            layout: self.pipe_layout,
            cache_only,
            for_uber: false,
        })
    }

    /// Builds an uber-shader stand-in pipeline for hybrid compilation mode.
    #[must_use]
    pub fn build_uber(
        &self,
        env: &PipeBuildEnv<'_>,
        key: &PipeKey,
        fixed_function_vs: bool,
        fs_depth: u32,
        fs_form: u32,
    ) -> vk::Pipeline {
        let opts = self.dev.caps().shader_gen_opts(self.dev.quirks());
        let vs_src = uber_gen_vs(&UberVsCfg {
            set: self.uber_set_index,
            fixed_function: fixed_function_vs,
            opts,
        });
        let fs_src = if fs_form == UBER_NONE {
            uber_gen_fs_empty(opts)
        } else {
            uber_gen_fs_with_form(self.uber_set_index, fs_depth, fs_form, opts)
        };
        let key_hash = key.key_hash() ^ 0x5542_4552;
        let (_, pipe) = self.compile_and_create_pipeline(CompilePipeArgs {
            compat: env.compat,
            pcache: env.pcache,
            gpl: env.gpl,
            compiler: env.compiler,
            key,
            key_hash,
            vs_src: &vs_src,
            fs_src: &fs_src,
            layout: self.uber_layout,
            cache_only: false,
            for_uber: true,
        });
        pipe
    }

    /// Pre-compiles the common uber-shader vertex and fragment SPIR-V variants
    /// into `pcache`, and when GPL + dynamic rendering are active also
    /// pre-compiles their Vulkan driver GPL shader libraries so first-use
    /// hybrid draws link without driver compilation stalls on the render
    /// thread.
    pub fn prewarm_uber(&self, env: &PipeBuildEnv<'_>, stop: &std::sync::atomic::AtomicBool) {
        let opts = self.dev.caps().shader_gen_opts(self.dev.quirks());
        for fixed_function in [false, true] {
            if stop.load(std::sync::atomic::Ordering::Acquire) {
                return;
            }
            let src = uber_gen_vs(&UberVsCfg { set: self.uber_set_index, fixed_function, opts });
            let _ = env.pcache.compile_cached(env.compiler, HleShaderStage::Vertex, &src);
        }
        for depth in [0u32, 1u32] {
            for form in [0u32, UBER_FULL] {
                if stop.load(std::sync::atomic::Ordering::Acquire) {
                    return;
                }
                let src = uber_gen_fs_with_form(self.uber_set_index, depth, form, opts);
                let _ = env.pcache.compile_cached(env.compiler, HleShaderStage::Fragment, &src);
            }
        }
        let Some(gpl) = env.gpl else {
            return;
        };
        if !gpl.is_enabled() || !self.dev.caps().dyn_render {
            return;
        }
        // Build the 4 VS (fixed_fn x zclamp) and 4 FS (depth x form) GPL shader
        // libraries once in the background, destroying the temporary dummy
        // linked pipelines while keeping the cached GPL library parts live.
        let mut dummy = PipeKey {
            color_fmt: vk::Format::B8G8R8A8_UNORM,
            depth_fmt: vk::Format::D24_UNORM_S8_UINT,
            has_stencil: true,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            color_write_mask: 0xF,
            use_vsh: true,
            use_psh: true,
            ..PipeKey::default()
        };
        let d = self.dev.device();
        let variants = [
            (false, false, 0u32, 0u32),
            (false, true, 0u32, UBER_FULL),
            (true, false, 1u32, 0u32),
            (true, true, 1u32, UBER_FULL),
        ];
        for (fixed_fn_vs, zclamp, fs_depth, fs_form) in variants {
            if stop.load(std::sync::atomic::Ordering::Acquire) {
                return;
            }
            dummy.use_vsh = !fixed_fn_vs;
            dummy.vsh_key.zclamp = u8::from(zclamp);
            dummy.ff_vs.zclamp = u8::from(zclamp);
            let p = self.build_uber(env, &dummy, fixed_fn_vs, fs_depth, fs_form);
            if p != vk::Pipeline::null() {
                // SAFETY: Temporary dummy pipeline was never submitted to any
                // command buffer; its GPL library parts remain cached in `gpl`.
                unsafe {
                    d.destroy_pipeline(p, None);
                }
            }
        }
    }

    /// Destroys all descriptor set layouts and pipeline layouts owned by this
    /// builder.
    ///
    /// # Safety
    ///
    /// No live pipelines or descriptor sets may still reference these layouts.
    pub unsafe fn destroy(&self) {
        let d = self.dev.device();
        // SAFETY: Device is idle and callers destroyed dependent pipelines first.
        unsafe {
            d.destroy_pipeline_layout(self.uber_layout, None);
            d.destroy_pipeline_layout(self.pipe_layout, None);
            d.destroy_descriptor_set_layout(self.uber_set_layout, None);
            if self.set3_push_layout != vk::DescriptorSetLayout::null() {
                d.destroy_descriptor_set_layout(self.set3_push_layout, None);
            }
            d.destroy_descriptor_set_layout(self.set2_layout, None);
            d.destroy_descriptor_set_layout(self.set1_layout, None);
            d.destroy_descriptor_set_layout(self.set0_layout, None);
        }
    }
}

struct CompilePipeArgs<'a> {
    compat: &'a CompatRender,
    pcache: &'a PipelineCache,
    gpl: Option<&'a GplCache>,
    compiler: &'a dyn GlslCompiler,
    key: &'a PipeKey,
    key_hash: u64,
    vs_src: &'a str,
    fs_src: &'a str,
    layout: vk::PipelineLayout,
    cache_only: bool,
    for_uber: bool,
}

impl DrawPipeBuilder {
    fn compile_and_create_pipeline(
        &self,
        args: CompilePipeArgs<'_>,
    ) -> (PipeBuildResult, vk::Pipeline) {
        let caps = self.dev.caps();
        if args.cache_only && !caps.cache_control {
            return (PipeBuildResult::CompileRequired, vk::Pipeline::null());
        }
        let d = self.dev.device();

        let (bindings, attrs) = self.build_vertex_input_descs(args.key);
        let vis = if caps.vids {
            vk::PipelineVertexInputStateCreateInfo::default()
        } else {
            vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&bindings)
                .vertex_attribute_descriptions(&attrs)
        };
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(args.key.topology);
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let poly_mode = match args.key.fill_mode {
            1 if caps.fill_lines => vk::PolygonMode::LINE,
            2 if caps.fill_lines => vk::PolygonMode::POINT,
            _ => vk::PolygonMode::FILL,
        };
        let cull = if caps.eds1 {
            vk::CullModeFlags::NONE
        } else {
            match args.key.cull_mode {
                1 => vk::CullModeFlags::FRONT,
                2 => vk::CullModeFlags::BACK,
                _ => vk::CullModeFlags::NONE,
            }
        };
        let zclamp = if args.key.use_vsh {
            args.key.vsh_key.zclamp != 0
        } else {
            args.key.ff_vs.zclamp != 0
        };
        let line_width = if caps.wide_lines && args.key.line_width_8 != 0 {
            f32::from(args.key.line_width_8) / 8.0
        } else {
            1.0
        };
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(zclamp && caps.depth_clamp)
            .depth_bias_enable(if caps.eds2 { false } else { args.key.depth_bias_enable })
            .polygon_mode(poly_mode)
            .cull_mode(cull)
            .front_face(if !caps.eds1 && args.key.front_face_ccw {
                vk::FrontFace::COUNTER_CLOCKWISE
            } else {
                vk::FrontFace::CLOCKWISE
            })
            .line_width(line_width);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let st_op = if caps.eds1 {
            vk::StencilOpState {
                fail_op: vk::StencilOp::KEEP,
                pass_op: vk::StencilOp::KEEP,
                depth_fail_op: vk::StencilOp::KEEP,
                compare_op: vk::CompareOp::ALWAYS,
                compare_mask: 0xFF,
                write_mask: 0xFF,
                reference: 0,
            }
        } else {
            vk::StencilOpState {
                fail_op: vk::StencilOp::from_raw(i32::from(args.key.stencil_fail)),
                pass_op: vk::StencilOp::from_raw(i32::from(args.key.stencil_pass)),
                depth_fail_op: vk::StencilOp::from_raw(i32::from(args.key.stencil_zfail)),
                compare_op: vk::CompareOp::from_raw(i32::from(args.key.stencil_func)),
                compare_mask: 0xFF,
                write_mask: 0xFF,
                reference: 0,
            }
        };
        let ds = if caps.eds1 {
            vk::PipelineDepthStencilStateCreateInfo::default().front(st_op).back(st_op)
        } else {
            vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(args.key.depth_test)
                .depth_write_enable(args.key.depth_write)
                .depth_compare_op(vk::CompareOp::from_raw(i32::from(args.key.depth_op)))
                .stencil_test_enable(args.key.stencil_enable)
                .front(st_op)
                .back(st_op)
        };

        let cba = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(args.key.blend_enable)
            .src_color_blend_factor(vk::BlendFactor::from_raw(i32::from(args.key.src_blend)))
            .dst_color_blend_factor(vk::BlendFactor::from_raw(i32::from(args.key.dst_blend)))
            .color_blend_op(vk::BlendOp::from_raw(i32::from(args.key.blend_op)))
            .src_alpha_blend_factor(vk::BlendFactor::from_raw(i32::from(args.key.src_blend)))
            .dst_alpha_blend_factor(vk::BlendFactor::from_raw(i32::from(args.key.dst_blend)))
            .alpha_blend_op(vk::BlendOp::from_raw(i32::from(args.key.blend_op)))
            .color_write_mask(vk::ColorComponentFlags::from_raw(u32::from(
                args.key.color_write_mask,
            )))];
        let color_atts = if args.key.color_fmt != vk::Format::UNDEFINED { &cba[..] } else { &[] };
        let logic_en =
            !args.key.blend_enable && (args.key.logic_op & !0xFu16) == 0x1500 && caps.logic_op;
        let logic_op = if logic_en {
            vk::LogicOp::from_raw(i32::from(args.key.logic_op & 0xF))
        } else {
            vk::LogicOp::COPY
        };
        let cb = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(logic_en)
            .logic_op(logic_op)
            .attachments(color_atts);

        let mut dyn_states = vec![
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::DEPTH_BIAS,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_COMPARE_MASK,
            vk::DynamicState::STENCIL_WRITE_MASK,
            vk::DynamicState::STENCIL_REFERENCE,
        ];
        if caps.vids {
            dyn_states.push(vk::DynamicState::VERTEX_INPUT_EXT);
        } else if caps.eds1 {
            dyn_states.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
        }
        if caps.eds1 {
            dyn_states.extend_from_slice(&[
                vk::DynamicState::CULL_MODE,
                vk::DynamicState::FRONT_FACE,
                vk::DynamicState::PRIMITIVE_TOPOLOGY,
                vk::DynamicState::DEPTH_TEST_ENABLE,
                vk::DynamicState::DEPTH_WRITE_ENABLE,
                vk::DynamicState::DEPTH_COMPARE_OP,
                vk::DynamicState::STENCIL_TEST_ENABLE,
                vk::DynamicState::STENCIL_OP,
            ]);
        }
        if caps.eds2 {
            dyn_states.push(vk::DynamicState::DEPTH_BIAS_ENABLE);
            dyn_states.push(vk::DynamicState::PRIMITIVE_RESTART_ENABLE);
        }
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let color_formats = [args.key.color_fmt];
        let color_fmt_slice =
            if args.key.color_fmt != vk::Format::UNDEFINED { &color_formats[..] } else { &[] };
        let mut ri = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(color_fmt_slice)
            .depth_attachment_format(args.key.depth_fmt)
            .stencil_attachment_format(if args.key.has_stencil {
                args.key.depth_fmt
            } else {
                vk::Format::UNDEFINED
            });

        let vs_text_hash = xxh64(args.vs_src.as_bytes(), 0x5653_4854).max(1);
        let fs_text_hash = xxh64(args.fs_src.as_bytes(), 0x4653_4854).max(1);
        let mono_text_hash = (vs_text_hash ^ fs_text_hash.rotate_left(17)).max(1);
        if !args.for_uber
            && (self.dev.drv_crash().is_text_blocked(vs_text_hash)
                || self.dev.drv_crash().is_text_blocked(fs_text_hash)
                || self.dev.drv_crash().is_text_blocked(mono_text_hash))
        {
            return (PipeBuildResult::Failed, vk::Pipeline::null());
        }

        // Fast GPL path when enabled and caller provided `GplCache`.
        if let Some(gpl) = args.gpl
            && gpl.is_enabled()
            && caps.dyn_render
        {
            let entry = c"main";
            let pre_stage = [vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .name(entry)];
            let fs_stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .name(entry);
            let uber_tag = if args.for_uber { 0x100u64 } else { 0u64 };
            let vi_hash = if caps.vids {
                (args.key.topology.as_raw() as u64) + 1 + uber_tag
            } else {
                xxh64(&args.key.to_bytes(), 0x101 ^ uber_tag)
            };
            let pre_seed = (0x202u64 ^ uber_tag)
                ^ (u64::from(zclamp && caps.depth_clamp) << 6)
                ^ (u64::from(args.key.fill_mode) << 7)
                ^ (u64::from(args.key.line_width_8) << 10)
                ^ if caps.eds1 {
                    0
                } else {
                    u64::from(args.key.cull_mode)
                        | (u64::from(args.key.front_face_ccw) << 3)
                        | ((args.key.topology.as_raw() as u64) << 28)
                }
                ^ if caps.eds2 { 0 } else { u64::from(args.key.depth_bias_enable) << 26 };
            let pre_hash = xxh64(args.vs_src.as_bytes(), pre_seed);
            let fs_seed = (0x303u64 ^ uber_tag)
                ^ if caps.eds1 {
                    0
                } else {
                    u64::from(args.key.depth_test)
                        | (u64::from(args.key.depth_write) << 1)
                        | (u64::from(args.key.depth_op) << 2)
                        | (u64::from(args.key.stencil_enable) << 6)
                        | (u64::from(args.key.stencil_func) << 7)
                        | (u64::from(args.key.stencil_fail) << 11)
                        | (u64::from(args.key.stencil_zfail) << 15)
                        | (u64::from(args.key.stencil_pass) << 19)
                };
            let fs_hash = xxh64(args.fs_src.as_bytes(), fs_seed);
            let out_hash = xxh64(
                &[
                    args.key.blend_enable as u8,
                    args.key.src_blend,
                    args.key.dst_blend,
                    args.key.blend_op,
                    args.key.color_write_mask,
                    args.key.has_stencil as u8,
                    u8::from(logic_en),
                    (args.key.logic_op & 0xF) as u8,
                ],
                (args.key.color_fmt.as_raw() as u64) ^ ((args.key.depth_fmt.as_raw() as u64) << 16),
            );
            let gpl_in = GplBuildInput {
                keys: GplKeys {
                    vi_key: vi_hash,
                    pre_key: pre_hash,
                    fs_key: fs_hash,
                    out_key: out_hash,
                },
                pre_stages: &pre_stage,
                fs_stage,
                vertex_input: &vis,
                input_assembly: &ia,
                viewport: &vp,
                rasterization: &rs,
                multisample: &ms,
                depth_stencil: &ds,
                color_blend: &cb,
                dynamic_state: &dy,
                rendering: &ri,
                layout: args.layout,
                cache_only: args.cache_only,
                have_only: false,
            };
            let mut mods_to_free = Vec::new();
            // SAFETY: Local pipeline state descriptors stay live across `build_or_link`.
            let out = unsafe {
                gpl.build_or_link(&self.dev, args.pcache, &gpl_in, |kind, stages| {
                    let (stage, src) = match kind {
                        GplPartKind::PreRaster => (HleShaderStage::Vertex, args.vs_src),
                        GplPartKind::FragmentShader => (HleShaderStage::Fragment, args.fs_src),
                        _ => return PipeBuildResult::Ok,
                    };
                    let words = if args.cache_only {
                        match args.pcache.peek_spirv(stage, src) {
                            Some(w) => w,
                            None => return PipeBuildResult::CompileRequired,
                        }
                    } else {
                        match args.pcache.compile_cached(args.compiler, stage, src) {
                            Ok(w) => w,
                            Err(e) => {
                                log::warn!(target: "gpu", "shader compile failed ({stage:?}): {e}");
                                return PipeBuildResult::Failed;
                            }
                        }
                    };
                    let Ok(sm) = self.dev.create_shader_module(&words) else {
                        return PipeBuildResult::Failed;
                    };
                    stages[0].module = sm;
                    mods_to_free.push(sm);
                    PipeBuildResult::Ok
                })
            };
            for sm in mods_to_free {
                // SAFETY: Shader modules are no longer referenced after sub-library creation.
                unsafe { d.destroy_shader_module(sm, None) };
            }
            if out.result == PipeBuildResult::Ok || out.result == PipeBuildResult::CompileRequired {
                return (out.result, out.pipeline);
            }
            if !args.for_uber
                && (self.dev.drv_crash().is_text_blocked(pre_hash)
                    || self.dev.drv_crash().is_text_blocked(fs_hash))
            {
                return (PipeBuildResult::Failed, vk::Pipeline::null());
            }
        }

        // Monolithic pipeline path.
        let vs_words = if args.cache_only {
            match args.pcache.peek_spirv(HleShaderStage::Vertex, args.vs_src) {
                Some(w) => w,
                None => return (PipeBuildResult::CompileRequired, vk::Pipeline::null()),
            }
        } else {
            match args.pcache.compile_cached(args.compiler, HleShaderStage::Vertex, args.vs_src) {
                Ok(w) => w,
                Err(e) => {
                    log::warn!(target: "gpu", "vertex shader compile failed: {e}");
                    return (PipeBuildResult::Failed, vk::Pipeline::null());
                }
            }
        };
        let fs_words = if args.cache_only {
            match args.pcache.peek_spirv(HleShaderStage::Fragment, args.fs_src) {
                Some(w) => w,
                None => return (PipeBuildResult::CompileRequired, vk::Pipeline::null()),
            }
        } else {
            match args.pcache.compile_cached(args.compiler, HleShaderStage::Fragment, args.fs_src) {
                Ok(w) => w,
                Err(e) => {
                    log::warn!(target: "gpu", "fragment shader compile failed: {e}");
                    return (PipeBuildResult::Failed, vk::Pipeline::null());
                }
            }
        };

        // SAFETY: Valid SPIR-V slices.
        let Ok(vm) = (unsafe { self.dev.create_shader_module(&vs_words) }) else {
            return (PipeBuildResult::Failed, vk::Pipeline::null());
        };
        // SAFETY: Valid SPIR-V slices.
        let Ok(fm) = (unsafe { self.dev.create_shader_module(&fs_words) }) else {
            // SAFETY: Cleanup vertex shader module.
            unsafe { d.destroy_shader_module(vm, None) };
            return (PipeBuildResult::Failed, vk::Pipeline::null());
        };

        let entry = c"main";
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vm)
                .name(entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fm)
                .name(entry),
        ];

        let mut gci = vk::GraphicsPipelineCreateInfo::default()
            .flags(if args.cache_only {
                vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
            } else {
                vk::PipelineCreateFlags::empty()
            })
            .stages(&stages)
            .vertex_input_state(&vis)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(args.layout);

        if caps.dyn_render {
            gci = gci.push_next(&mut ri);
        } else if let Ok(rp) = args.compat.get_or_create_pipeline_render_pass(
            &self.dev,
            args.key.color_fmt,
            args.key.depth_fmt,
        ) {
            gci = gci.render_pass(rp);
        }

        let prev_text =
            if args.for_uber { 0 } else { DrvCrashTracker::set_active_text(mono_text_hash) };
        self.dev.drv_crash().begin_pipe(args.key_hash);
        // SAFETY: All borrowed pipeline creation descriptors remain valid across the call.
        let create_res =
            unsafe { d.create_graphics_pipelines(args.pcache.vk_cache(), &[gci], None) };
        self.dev.drv_crash().end_pipe();
        if !args.for_uber {
            DrvCrashTracker::set_active_text(prev_text);
        }

        // SAFETY: Shader modules are no longer needed after pipeline creation.
        unsafe {
            d.destroy_shader_module(vm, None);
            d.destroy_shader_module(fm, None);
        }

        match create_res {
            Ok(mut pipes) => {
                let p = pipes.pop().unwrap_or(vk::Pipeline::null());
                if p != vk::Pipeline::null() && !args.cache_only {
                    args.pcache.note_compiled();
                }
                if p == vk::Pipeline::null() {
                    if !args.for_uber {
                        self.dev.drv_crash().record_text_crash(mono_text_hash);
                    }
                    (PipeBuildResult::Failed, vk::Pipeline::null())
                } else {
                    (PipeBuildResult::Ok, p)
                }
            }
            Err((_, vk::Result::PIPELINE_COMPILE_REQUIRED)) => {
                (PipeBuildResult::CompileRequired, vk::Pipeline::null())
            }
            Err((_, e)) => {
                log::warn!(target: "gpu", "pipeline create failed: {e:?}");
                if !args.for_uber {
                    self.dev.drv_crash().record_text_crash(mono_text_hash);
                }
                (PipeBuildResult::Failed, vk::Pipeline::null())
            }
        }
    }
    fn build_vertex_input_descs(
        &self,
        key: &PipeKey,
    ) -> (Vec<vk::VertexInputBindingDescription>, Vec<vk::VertexInputAttributeDescription>) {
        let mut bindings = Vec::new();
        let mut attrs = Vec::new();
        if key.nbind > 0 {
            let nb = usize::from(key.nbind).min(HLE_DRAW_MAX_BIND);
            for (b, &stride) in key.vstrides.iter().enumerate().take(nb) {
                bindings.push(vk::VertexInputBindingDescription {
                    binding: b as u32,
                    stride: u32::from(stride),
                    input_rate: vk::VertexInputRate::VERTEX,
                });
            }
            for (loc, &packed) in key.vattr.iter().enumerate() {
                let fmt_byte = (packed & 0xFF) as u8;
                if vat_count(fmt_byte) == 0 {
                    continue;
                }
                let binding = (packed >> 8) & 0xFF;
                if binding >= u32::from(key.nbind) {
                    continue;
                }
                let (mut f, kind, _) = self.vat_format(fmt_byte, key.use_vsh);
                if !key.use_vsh && kind == 2 && loc != 1 {
                    f = vk::Format::UNDEFINED;
                }
                if f == vk::Format::UNDEFINED {
                    continue;
                }
                attrs.push(vk::VertexInputAttributeDescription {
                    location: loc as u32,
                    binding,
                    format: f,
                    offset: packed >> 16,
                });
            }
        } else if key.imm {
            bindings.push(vk::VertexInputBindingDescription {
                binding: 0,
                stride: if key.fvf_stride != 0 { u32::from(key.fvf_stride) } else { 8 * 16 },
                input_rate: vk::VertexInputRate::VERTEX,
            });
            let fvf = key.ff_vs.fvf;
            let mut used = [false; 8];
            used[0] = true;
            used[1] = (fvf & FVF_NORMAL) != 0;
            used[2] = (fvf & FVF_DIFFUSE) != 0;
            used[3] = (fvf & FVF_SPECULAR) != 0;
            let ntc = ((fvf & FVF_TEXCOUNT_MASK) >> FVF_TEXCOUNT_SHIFT).min(4) as usize;
            for u in &mut used[4..4 + ntc] {
                *u = true;
            }
            for (loc, &u) in used.iter().enumerate() {
                if u {
                    attrs.push(vk::VertexInputAttributeDescription {
                        location: loc as u32,
                        binding: 0,
                        format: vk::Format::R32G32B32A32_SFLOAT,
                        offset: (loc as u32) * 16,
                    });
                }
            }
        } else if key.fvf != 0 {
            let (mut fvf_a, computed_stride) = build_fvf_attrs(key.fvf);
            attrs.append(&mut fvf_a);
            bindings.push(vk::VertexInputBindingDescription {
                binding: 0,
                stride: if key.fvf_stride != 0 {
                    u32::from(key.fvf_stride)
                } else {
                    computed_stride
                },
                input_rate: vk::VertexInputRate::VERTEX,
            });
            if key.cur_diffuse {
                bindings.push(vk::VertexInputBindingDescription {
                    binding: 1,
                    stride: 0,
                    input_rate: vk::VertexInputRate::VERTEX,
                });
                attrs.push(vk::VertexInputAttributeDescription {
                    location: 2,
                    binding: 1,
                    format: vk::Format::R32G32B32A32_SFLOAT,
                    offset: 0,
                });
            }
        }
        (bindings, attrs)
    }
}

fn build_fvf_attrs(fvf: u32) -> (Vec<vk::VertexInputAttributeDescription>, u32) {
    let mut attrs = Vec::with_capacity(12);
    let mut off = 0u32;
    let pos = fvf & FVF_POSITION_MASK;
    if pos == FVF_XYZRHW {
        attrs.push(vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: off,
        });
        off += 16;
    } else if pos != 0 {
        attrs.push(vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: off,
        });
        off += 12;
        let nw = if pos >= 0x006 { (pos - 0x004) / 2 } else { 0 };
        if nw > 0 {
            let wfmt = match nw.min(4) {
                1 => vk::Format::R32_SFLOAT,
                2 => vk::Format::R32G32_SFLOAT,
                3 => vk::Format::R32G32B32_SFLOAT,
                _ => vk::Format::R32G32B32A32_SFLOAT,
            };
            attrs.push(vk::VertexInputAttributeDescription {
                location: 8,
                binding: 0,
                format: wfmt,
                offset: off,
            });
            off += nw * 4;
        }
    }
    if (fvf & FVF_NORMAL) != 0 {
        attrs.push(vk::VertexInputAttributeDescription {
            location: 1,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: off,
        });
        off += 12;
    }
    if (fvf & FVF_PSIZE) != 0 {
        attrs.push(vk::VertexInputAttributeDescription {
            location: 9,
            binding: 0,
            format: vk::Format::R32_SFLOAT,
            offset: off,
        });
        off += 4;
    }
    if (fvf & FVF_DIFFUSE) != 0 {
        attrs.push(vk::VertexInputAttributeDescription {
            location: 2,
            binding: 0,
            format: vk::Format::B8G8R8A8_UNORM,
            offset: off,
        });
        off += 4;
    }
    if (fvf & FVF_SPECULAR) != 0 {
        attrs.push(vk::VertexInputAttributeDescription {
            location: 3,
            binding: 0,
            format: vk::Format::B8G8R8A8_UNORM,
            offset: off,
        });
        off += 4;
    }
    let ntc = ((fvf & FVF_TEXCOUNT_MASK) >> FVF_TEXCOUNT_SHIFT).min(4);
    for i in 0..ntc {
        let sz = fvf_tex_size(fvf, i);
        let tfmt = match sz {
            1 => vk::Format::R32_SFLOAT,
            2 => vk::Format::R32G32_SFLOAT,
            3 => vk::Format::R32G32B32_SFLOAT,
            _ => vk::Format::R32G32B32A32_SFLOAT,
        };
        attrs.push(vk::VertexInputAttributeDescription {
            location: 4 + i,
            binding: 0,
            format: tfmt,
            offset: off,
        });
        off += sz * 4;
    }
    (attrs, off)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct UberPipeKey {
    fixed_fn_vs: bool,
    fs_depth: u32,
    fs_form: u32,
    color_fmt: vk::Format,
    depth_fmt: vk::Format,
    has_stencil: bool,
    blend_enable: bool,
    src_blend: u8,
    dst_blend: u8,
    blend_op: u8,
    color_write_mask: u8,
    fill_mode: u8,
    line_width_8: u16,
    zclamp: bool,
    topo_class: u8,
}

/// Priority rank base for draw-owned pipelines built behind first-draw and
/// interpreter warm-up jobs.
const BUILD_RANK_OWN: u32 = 2;

/// Computes the compilation priority rank for a draw's specialized pipeline
/// (lowest rank compiles first): full-screen / non-depth-laying passes go
/// ahead of depth-laying scene geometry, and within each tier draws with fewer
/// vertices (wider screen-space triangles) build first.
#[inline]
fn build_rank(draw: &HleCmdDraw, lays: bool) -> u32 {
    BUILD_RANK_OWN + if lays { 0x10000 } else { 0 } + draw.count.min(0xFFFF)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct MirrorSlot {
    views: [vk::ImageView; 3],
    layouts: [vk::ImageLayout; 3],
}

/// Cross-frame descriptor-set lookup key for non-bindless devices.
///
/// Keys each texture stage by the monotonic write generation ID of its slot
/// rather than raw `VkImageView` handles so recycled view handles after image
/// destruction can never alias stale sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FixedKey {
    ids: [u64; 4],
    smps: [vk::Sampler; 4],
}

#[derive(Default)]
struct FixedGen {
    pools: Vec<vk::DescriptorPool>,
    cur_pool: usize,
    sets: FastHashMap<FixedKey, vk::DescriptorSet>,
    retire: u32,
}

/// Cached dynamic Vulkan graphics state for the active command buffer so
/// unchanged `vkCmdSet*`, descriptor-set, push-constant, and vertex-input binds
/// are skipped between draws (allowing `StripBatcher` to merge consecutive
/// identical strips into one primitive-restart indexed draw).
#[derive(Clone, Copy)]
struct BoundDynState {
    vp: [u32; 6],
    sc: (i32, i32, u32, u32),
    cull_mode: u8,
    front_face_ccw: bool,
    topology: vk::PrimitiveTopology,
    depth_test: bool,
    depth_write: bool,
    depth_op: u8,
    stencil_enable: bool,
    stencil_ops: [u8; 4],
    raster_bias: bool,
    depth_bias: (u32, u32),
    blend_consts: [u32; 4],
    stencil_cmp: u32,
    stencil_write: u32,
    stencil_ref: u32,
    set0: (vk::PipelineLayout, vk::DescriptorSet),
    set1: (vk::PipelineLayout, vk::DescriptorSet, u32),
    pc_valid: bool,
    pc_layout: vk::PipelineLayout,
    pc: [u8; PUSH_CONSTANTS_SIZE],
    vi_valid: bool,
    vi_nbinds: usize,
    vi_nattrs: usize,
    vi_binds: [vk::VertexInputBindingDescription2EXT<'static>; HLE_DRAW_MAX_BIND],
    vi_attrs: [vk::VertexInputAttributeDescription2EXT<'static>; HLE_DRAW_ATTRS],
    vb_valid: bool,
    vb_nbinds: usize,
    vb_bufs: [vk::Buffer; HLE_DRAW_MAX_BIND],
    vb_offs: [u64; HLE_DRAW_MAX_BIND],
    vb_strides: [u64; HLE_DRAW_MAX_BIND],
}

impl Default for BoundDynState {
    fn default() -> Self {
        Self {
            vp: [0; 6],
            sc: (0, 0, 0, 0),
            cull_mode: 0,
            front_face_ccw: false,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            depth_test: false,
            depth_write: false,
            depth_op: 0,
            stencil_enable: false,
            stencil_ops: [0; 4],
            raster_bias: false,
            depth_bias: (0, 0),
            blend_consts: [0; 4],
            stencil_cmp: 0,
            stencil_write: 0,
            stencil_ref: 0,
            set0: (vk::PipelineLayout::null(), vk::DescriptorSet::null()),
            set1: (vk::PipelineLayout::null(), vk::DescriptorSet::null(), 0),
            pc_valid: false,
            pc_layout: vk::PipelineLayout::null(),
            pc: [0; PUSH_CONSTANTS_SIZE],
            vi_valid: false,
            vi_nbinds: 0,
            vi_nattrs: 0,
            vi_binds: [vk::VertexInputBindingDescription2EXT::default(); HLE_DRAW_MAX_BIND],
            vi_attrs: [vk::VertexInputAttributeDescription2EXT::default(); HLE_DRAW_ATTRS],
            vb_valid: false,
            vb_nbinds: 0,
            vb_bufs: [vk::Buffer::null(); HLE_DRAW_MAX_BIND],
            vb_offs: [0; HLE_DRAW_MAX_BIND],
            vb_strides: [0; HLE_DRAW_MAX_BIND],
        }
    }
}

impl BoundDynState {
    #[inline]
    fn vi_matches(
        &self,
        binds: &[vk::VertexInputBindingDescription2EXT<'_>],
        attrs: &[vk::VertexInputAttributeDescription2EXT<'_>],
    ) -> bool {
        if !self.vi_valid || self.vi_nbinds != binds.len() || self.vi_nattrs != attrs.len() {
            return false;
        }
        for (a, b) in self.vi_binds[..self.vi_nbinds].iter().zip(binds) {
            if a.binding != b.binding
                || a.stride != b.stride
                || a.input_rate != b.input_rate
                || a.divisor != b.divisor
            {
                return false;
            }
        }
        for (a, b) in self.vi_attrs[..self.vi_nattrs].iter().zip(attrs) {
            if a.location != b.location
                || a.binding != b.binding
                || a.format != b.format
                || a.offset != b.offset
            {
                return false;
            }
        }
        true
    }

    #[inline]
    fn vb_matches(&self, bufs: &[vk::Buffer], offs: &[u64], strides: &[u64]) -> bool {
        self.vb_valid
            && self.vb_nbinds == bufs.len()
            && self.vb_bufs[..self.vb_nbinds] == *bufs
            && self.vb_offs[..self.vb_nbinds] == *offs
            && self.vb_strides[..self.vb_nbinds] == *strides
    }
}

#[derive(Clone, Copy, Default)]
struct FbLast {
    set: vk::DescriptorSet,
    rt: vk::ImageView,
    z: vk::ImageView,
    rl: vk::ImageLayout,
    zl: vk::ImageLayout,
}

/// Execution context passed into [`DrawEngine::cmd_draw`].
pub struct DrawExecCtx<'a> {
    /// Vulkan 1.1 compatibility helper.
    pub compat: &'a CompatRender,
    /// On-disk SPIR-V & pipeline cache.
    pub pcache: &'a PipelineCache,
    /// Graphics pipeline library cache.
    pub gpl: &'a GplCache,
    /// GLSL-to-SPIR-V compiler.
    pub compiler: &'a dyn GlslCompiler,
    /// Asynchronous pipeline worker pool.
    pub pipe_async: &'a mut PipeAsync,
    /// Surface and texture pool.
    pub surf_pool: &'a mut SurfPool,
    /// Deferred destruction queue.
    pub retire: &'a mut RetireQueue,
    /// Staging arena reader for command-ring data.
    pub arena: &'a ArenaReader,
    /// Optional zero-copy guest RAM Vulkan buffer.
    pub guest_ram_vk: Option<&'a GuestRamVk>,
    /// Current frame swap counter (for Hybrid frame boundaries and `target_redrawn`).
    pub swap_count: u64,
    /// Monotonic GPU submission sequence number.
    pub submit_seq: u64,
}

struct SnapEntry {
    w: u32,
    h: u32,
    fmt: vk::Format,
    swz: u32,
    is_depth: bool,
    image: vk::Image,
    mem: vk::DeviceMemory,
    view: vk::ImageView,
    layout: vk::ImageLayout,
    slot: u32,
    wgen: u64,
}

/// Parameters passed to [`DrawEngine::tex_prep`].
pub struct TexPrepReq<'a> {
    /// Vulkan 1.1 compatibility helper.
    pub compat: &'a CompatRender,
    /// GLSL-to-SPIR-V compiler.
    pub compiler: &'a dyn GlslCompiler,
    /// Depth-read / box-downsample pass owner.
    pub zread: &'a mut ZReadPass,
    /// Surface and texture pool.
    pub surf_pool: &'a mut SurfPool,
    /// Deferred destruction queue.
    pub retire: &'a mut RetireQueue,
    /// Active frame slot index.
    pub slot: usize,
    /// Monotonic GPU submission sequence number.
    pub submit_seq: u64,
}

#[derive(Clone, PartialEq, Eq)]
struct LastPipeKey {
    state_gen: u64,
    surf_gen: u64,
    rt_id: u32,
    ds_id: u32,
    rt_scale: u32,
    active_zeq: u8,
    has_snap: bool,
    has_zsnap: bool,
    rt_xa: bool,
    vis_open: bool,
    vsh: u64,
    prim: u32,
    nbind: u32,
    imm: u32,
    fvf: u32,
    stride: u32,
    attr: [u32; HLE_DRAW_ATTRS],
    bind_stride: [u32; HLE_DRAW_MAX_BIND],
    tex_sig: [u32; HLE_TSS_STAGES],
    tex_unset: u32,
    tex_lin: u32,
    tex_ord: u32,
    tex_zcol: u32,
    tex_edge: u32,
    tex_rect: [u32; HLE_TSS_STAGES],
    taps: u32,
    flat2d: u8,
    psize: u16,
    one_w: u8,
    aa_corner: u8,
    flags: u8,
    ff_lights: u32,
    wscale_bits: u32,
    zscale_bits: u32,
    zconst_bits: u32,
    zmin_bits: u32,
    zmax_bits: u32,
    border_own_mask: u8,
    border_cols: [u32; 4],
    tex_filter_bits: [u32; 4],
}

struct LastPipeCache {
    key: LastPipeKey,
    built: Arc<BuiltDrawState>,
    key_hash: u64,
    pipe: vk::Pipeline,
}

struct PushConstInput<'a> {
    surf_pool: &'a SurfPool,
    draw: &'a HleCmdDraw,
    pipe_key: &'a PipeKey,
    tex_words: &'a [u32; 4],
    stage_flags: u32,
    rt_geom: (u32, u32, u32),
    vp: &'a HleCmdViewport,
    built: &'a BuiltDrawState,
    vfirst: u32,
}

/// Decoded declared-stream vertex attributes stored inline on the stack.
#[derive(Clone, Copy)]
pub struct DeclAttrs {
    /// Attribute descriptions (`0..len` valid).
    pub attrs: [vk::VertexInputAttributeDescription2EXT<'static>; HLE_DRAW_ATTRS],
    /// Number of valid attribute descriptions in [`Self::attrs`].
    pub len: usize,
    /// Bitmask of active attribute locations.
    pub in_mask: u32,
    /// Bitmask of integer-format attributes.
    pub int_mask: u16,
    /// Bitmask of compressed-normal attributes.
    pub cmp_mask: u16,
    /// Bitmask of attributes requiring `w = 1` fixup.
    pub w1_mask: u16,
}

impl Default for DeclAttrs {
    fn default() -> Self {
        Self {
            attrs: [vk::VertexInputAttributeDescription2EXT::default(); HLE_DRAW_ATTRS],
            len: 0,
            in_mask: 0,
            int_mask: 0,
            cmp_mask: 0,
            w1_mask: 0,
        }
    }
}

struct PreparedVertexInput {
    vfirst: u32,
    nbinds: usize,
    nattrs: usize,
    vbind_descs: [vk::VertexInputBindingDescription2EXT<'static>; HLE_DRAW_MAX_BIND],
    vattr_descs: [vk::VertexInputAttributeDescription2EXT<'static>; HLE_DRAW_ATTRS],
    vbufs: [vk::Buffer; HLE_DRAW_MAX_BIND],
    voffs: [u64; HLE_DRAW_MAX_BIND],
    vstrides: [u64; HLE_DRAW_MAX_BIND],
}

struct VertexInputReq<'a> {
    arena: &'a ArenaReader,
    guest_ram_vk: Option<&'a GuestRamVk>,
    draw: &'a HleCmdDraw,
    pipe_key: &'a PipeKey,
    decl_ad: &'a [vk::VertexInputAttributeDescription2EXT<'static>],
    cur_diffuse: bool,
    using_uber: bool,
}

struct GCopyEntry {
    src: u32,
    wgen: u64,
    used: u64,
    fmt: vk::Format,
    w: u32,
    h: u32,
    swz: u32,
    image: vk::Image,
    mem: vk::DeviceMemory,
    view: vk::ImageView,
    sview: vk::ImageView,
    layout: vk::ImageLayout,
    slot: u32,
}

#[derive(Clone, Copy)]
struct SurfSlotEntry {
    slot: u32,
    view: vk::ImageView,
    cube: vk::ImageView,
    view_gen: u64,
}

/// Core draw engine managing descriptors, samplers, dynamic buffers, pipelines,
/// and draw recording.
pub struct DrawEngine {
    dev: Arc<VkDevice>,
    builder: Arc<DrawPipeBuilder>,
    anisotropy: u8,
    bindless_pool: vk::DescriptorPool,
    bindless_set: vk::DescriptorSet,
    fixed_frames: [FixedGen; FRAMES_IN_FLIGHT],
    fixed_gen: usize,
    mirror: Vec<MirrorSlot>,
    mirror_id: Vec<u64>,
    next_mirror_id: u64,
    last_completed: u64,
    set1_pool: vk::DescriptorPool,
    set1_set: vk::DescriptorSet,
    set1_arena_set: vk::DescriptorSet,
    ubo_align: u32,
    set3_push_set: vk::DescriptorSet,
    uber_set: vk::DescriptorSet,
    dyn_buf: MappedBuffer,
    dyn_slot: usize,
    dyn_off: u64,
    const_cache: FastHashMap<(bool, u32), u32>,
    uber_cfg_cache: FastHashMap<(u64, u64), u32>,
    stage_buf: MappedBuffer,
    stage_off: u64,
    white_img: vk::Image,
    white_mem: vk::DeviceMemory,
    white_view_2d: vk::ImageView,
    white_cube_img: vk::Image,
    white_cube_mem: vk::DeviceMemory,
    white_view_cube: vk::ImageView,
    white_3d_img: vk::Image,
    white_3d_mem: vk::DeviceMemory,
    white_view_3d: vk::ImageView,
    dummies_ready: bool,
    default_sampler: vk::Sampler,
    samplers: FastHashMap<SamplerKey, (u32, vk::Sampler, vk::Sampler, i32, u64)>,
    smp_clock: u64,
    free_smp_slots: Vec<u32>,
    retiring_smps: VecDeque<(u64, u32, vk::Sampler, vk::Sampler)>,
    next_sampler_slot: u32,
    tex_slots: FastHashMap<u32, u32>,
    surf_slots: FastHashMap<(u32, u32), SurfSlotEntry>,
    free_tex_slots: Vec<u32>,
    retiring_tex_slots: VecDeque<(u64, u32)>,
    next_tex_slot: u32,
    vsh_progs: FastHashMap<u64, Vec<[u32; 4]>>,
    vsh_back: FastHashMap<u64, bool>,
    pipelines: FastHashMap<u64, vk::Pipeline>,
    uber_pipelines: FastHashMap<UberPipeKey, vk::Pipeline>,
    pending_async: FastHashMap<u64, u64>,
    uber_vpend: FastHashMap<u64, u32>,
    uber_only: FastHashSet<u64>,
    uber_swap: u64,
    failed_pipes: FastHashSet<u64>,
    state: HleCmdState,
    st_valid: bool,
    state_gen: u64,
    stage_smp_cache: [(u64, u64, u32, vk::Sampler, i32); HLE_TSS_STAGES],
    vis_open: bool,
    decl_cache: Option<(bool, u32, [u32; HLE_DRAW_ATTRS], DeclAttrs)>,
    pipe_cache: [Option<Box<LastPipeCache>>; 8],
    last_draw: Option<HleCmdDraw>,
    more_valid: bool,
    more_vfirst: u32,
    more_cb: vk::CommandBuffer,
    bound_pipe: vk::Pipeline,
    bound_dyn: BoundDynState,
    state_dirty: bool,
    depth_dirty: bool,
    bc_lost: bool,
    verts_drawn: u64,
    pipes_bound: u64,
    batcher: StripBatcher,
    snaps: Vec<SnapEntry>,
    active_snap: Option<(u32, u32)>,
    active_zsnap: Option<(u32, u32)>,
    zsnap_cur: Option<usize>,
    gcopies: Vec<GCopyEntry>,
    fb_pools: [vk::DescriptorPool; FRAMES_IN_FLIGHT],
    fb_pooled: bool,
    fb_last: FbLast,
    active_zeq: u8,
    ahead_st: HleCmdState,
    ahead_st_valid: bool,
    ahead_fut: HleCmdState,
    ahead_fut_valid: bool,
    need_ahead: bool,
}

impl DrawEngine {
    /// Initializes descriptor pools, dynamic buffers, fallback white textures,
    /// sampler cache, and strip batcher on `dev`.
    pub fn new(
        dev: Arc<VkDevice>,
        anisotropy: u8,
        arena_vk_buf: Option<vk::Buffer>,
    ) -> Result<Self, vk::Result> {
        let builder = Arc::new(DrawPipeBuilder::new(Arc::clone(&dev))?);
        let caps = dev.caps();
        let d = dev.device();

        let dyn_buf = MappedBuffer::new_arena(
            Arc::clone(&dev),
            (FRAMES_IN_FLIGHT as u64) * DYN_RING_SLOT_BYTES,
            vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        let stage_buf = MappedBuffer::new_arena(
            Arc::clone(&dev),
            (FRAMES_IN_FLIGHT as u64) * STAGE_BUF_SLOT_BYTES,
            vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::INDEX_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC,
        )?;

        // Default linear clamp sampler.
        let smp_ci = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        // SAFETY: Valid sampler create info on `dev`.
        let default_sampler = unsafe { d.create_sampler(&smp_ci, None) }?;

        // Fallback 1x1 white textures (2D, cube, 3D).
        let (white_img, white_mem, white_view_2d) = create_dummy_image(&dev, false, false)?;
        let (white_cube_img, white_cube_mem, white_view_cube) =
            create_dummy_image(&dev, true, false)?;
        let (white_3d_img, white_3d_mem, white_view_3d) = create_dummy_image(&dev, false, true)?;

        // Set 0 descriptor pool (bindless or per-slot fixed).
        let (bindless_pool, bindless_set) = if caps.bindless {
            let smp_pool_cnt = if caps.border_two { 2 * MAX_SAMPLERS } else { MAX_SAMPLERS };
            let sizes = [
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::SAMPLED_IMAGE,
                    descriptor_count: MAX_IMAGES * 3,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::SAMPLER,
                    descriptor_count: smp_pool_cnt,
                },
            ];
            let pci = vk::DescriptorPoolCreateInfo::default()
                .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                .max_sets(1)
                .pool_sizes(&sizes);
            // SAFETY: Valid pool create info on `dev`.
            let pool = unsafe { d.create_descriptor_pool(&pci, None) }?;
            let ls = [builder.set0_layout];
            let ai =
                vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&ls);
            // SAFETY: `pool` was sized for 1 set of `set0_layout`.
            let set = unsafe { d.allocate_descriptor_sets(&ai) }?[0];
            (pool, set)
        } else {
            (vk::DescriptorPool::null(), vk::DescriptorSet::null())
        };
        let fixed_frames = std::array::from_fn(|_| FixedGen::default());

        // Shared pool for Set 1 (constants UBO + optional zero-copy arena UBO),
        // optional Set 3 (push SSBO), and UberCfg UBO.
        let has_arena_ubo = arena_vk_buf.is_some_and(|b| b != vk::Buffer::null());
        let mut s1_sizes = vec![vk::DescriptorPoolSize {
            ty: vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
            descriptor_count: if has_arena_ubo { 3 } else { 2 },
        }];
        if builder.set3_push_layout != vk::DescriptorSetLayout::null() {
            s1_sizes.push(vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
                descriptor_count: 1,
            });
        }
        let s1_pci = vk::DescriptorPoolCreateInfo::default()
            .max_sets(if has_arena_ubo { 4 } else { 3 })
            .pool_sizes(&s1_sizes);
        // SAFETY: Valid descriptor pool create info on `dev`.
        let set1_pool = unsafe { d.create_descriptor_pool(&s1_pci, None) }?;

        let mut dyn_layouts = vec![builder.set1_layout, builder.uber_set_layout];
        let arena_idx = if has_arena_ubo {
            let idx = dyn_layouts.len();
            dyn_layouts.push(builder.set1_layout);
            Some(idx)
        } else {
            None
        };
        let push_idx = if builder.set3_push_layout != vk::DescriptorSetLayout::null() {
            let idx = dyn_layouts.len();
            dyn_layouts.push(builder.set3_push_layout);
            Some(idx)
        } else {
            None
        };
        let s1_ai = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(set1_pool)
            .set_layouts(&dyn_layouts);
        // SAFETY: `set1_pool` was sized for these dynamic buffer sets.
        let dyn_sets = unsafe { d.allocate_descriptor_sets(&s1_ai) }?;
        let set1_set = dyn_sets[0];
        let uber_set = dyn_sets[1];
        let set1_arena_set = arena_idx.map_or(vk::DescriptorSet::null(), |i| dyn_sets[i]);
        let set3_push_set = push_idx.map_or(vk::DescriptorSet::null(), |i| dyn_sets[i]);

        // Point dynamic sets at `dyn_buf` (and `set1_arena_set` directly at `arena_vk_buf`).
        let ubo_range = ((VSH_CONSTANTS + VSH_CUR_REGS) * 16) as u64;
        let ubo_bi =
            [vk::DescriptorBufferInfo { buffer: dyn_buf.buffer(), offset: 0, range: 4096 }];
        let arena_ubo_bi = [vk::DescriptorBufferInfo {
            buffer: arena_vk_buf.unwrap_or(vk::Buffer::null()),
            offset: 0,
            range: ubo_range,
        }];
        let ub_bi = [vk::DescriptorBufferInfo {
            buffer: dyn_buf.buffer(),
            offset: 0,
            range: UBER_BYTES as u64,
        }];
        let push_bi = [vk::DescriptorBufferInfo {
            buffer: dyn_buf.buffer(),
            offset: 0,
            range: PUSH_CONSTANTS_SIZE as u64,
        }];
        let mut dyn_writes = vec![
            vk::WriteDescriptorSet::default()
                .dst_set(set1_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                .buffer_info(&ubo_bi),
            vk::WriteDescriptorSet::default()
                .dst_set(uber_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                .buffer_info(&ub_bi),
        ];
        if set1_arena_set != vk::DescriptorSet::null() {
            dyn_writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set1_arena_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .buffer_info(&arena_ubo_bi),
            );
        }
        if set3_push_set != vk::DescriptorSet::null() {
            dyn_writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set3_push_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC)
                    .buffer_info(&push_bi),
            );
        }
        // SAFETY: `dyn_writes` reference live sets, `dyn_buf`, and `arena_vk_buf`.
        unsafe {
            d.update_descriptor_sets(&dyn_writes, &[]);
        }
        let ubo_align = (dev.props().limits.min_uniform_buffer_offset_alignment as u32).max(1);

        let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let mirror = vec![
            MirrorSlot {
                views: [white_view_2d, white_view_cube, white_view_3d],
                layouts: [ro, ro, ro],
            };
            MAX_IMAGES as usize
        ];
        let mirror_id = vec![0u64; MAX_IMAGES as usize];
        let batcher = StripBatcher::new(&dev);

        let fb_pooled = caps.fbfetch && dev.khr_push_descriptor().is_none();
        let mut fb_pools = [vk::DescriptorPool::null(); FRAMES_IN_FLIGHT];
        if fb_pooled {
            let sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::INPUT_ATTACHMENT,
                descriptor_count: FB_SETS_PER_SLOT * 2,
            }];
            let pci = vk::DescriptorPoolCreateInfo::default()
                .max_sets(FB_SETS_PER_SLOT)
                .pool_sizes(&sizes);
            for slot in &mut fb_pools {
                // SAFETY: Valid descriptor pool create info on `dev`.
                *slot = unsafe { d.create_descriptor_pool(&pci, None) }?;
            }
        }

        let mut engine = Self {
            dev,
            builder,
            anisotropy: anisotropy.clamp(1, 16),
            bindless_pool,
            bindless_set,
            fixed_frames,
            fixed_gen: 0,
            mirror,
            mirror_id,
            next_mirror_id: 0,
            last_completed: 0,
            set1_pool,
            set1_set,
            set1_arena_set,
            ubo_align,
            set3_push_set,
            uber_set,
            dyn_buf,
            dyn_slot: 0,
            dyn_off: 0,
            const_cache: FastHashMap::default(),
            uber_cfg_cache: FastHashMap::default(),
            stage_buf,
            stage_off: 0,
            white_img,
            white_mem,
            white_view_2d,
            white_cube_img,
            white_cube_mem,
            white_view_cube,
            white_3d_img,
            white_3d_mem,
            white_view_3d,
            dummies_ready: false,
            default_sampler,
            samplers: FastHashMap::default(),
            smp_clock: 0,
            free_smp_slots: Vec::new(),
            retiring_smps: VecDeque::new(),
            next_sampler_slot: 1,
            tex_slots: FastHashMap::default(),
            surf_slots: FastHashMap::default(),
            free_tex_slots: Vec::new(),
            retiring_tex_slots: VecDeque::new(),
            next_tex_slot: 1,
            vsh_progs: FastHashMap::default(),
            vsh_back: FastHashMap::default(),
            pipelines: FastHashMap::default(),
            uber_pipelines: FastHashMap::default(),
            pending_async: FastHashMap::default(),
            uber_vpend: FastHashMap::default(),
            uber_only: FastHashSet::default(),
            uber_swap: 0,
            failed_pipes: FastHashSet::default(),
            state: HleCmdState::default(),
            st_valid: false,
            state_gen: 1,
            stage_smp_cache: [(0, 0, 0, default_sampler, 0); HLE_TSS_STAGES],
            vis_open: false,
            decl_cache: None,
            pipe_cache: [const { None }; 8],
            last_draw: None,
            more_valid: false,
            more_vfirst: 0,
            more_cb: vk::CommandBuffer::null(),
            bound_pipe: vk::Pipeline::null(),
            bound_dyn: BoundDynState::default(),
            state_dirty: true,
            depth_dirty: true,
            bc_lost: false,
            verts_drawn: 0,
            pipes_bound: 0,
            batcher,
            snaps: Vec::new(),
            active_snap: None,
            active_zsnap: None,
            zsnap_cur: None,
            gcopies: Vec::new(),
            fb_pools,
            fb_pooled,
            fb_last: FbLast::default(),
            active_zeq: 0,
            ahead_st: HleCmdState::default(),
            ahead_st_valid: false,
            ahead_fut: HleCmdState::default(),
            ahead_fut_valid: false,
            need_ahead: false,
        };

        // Seed slot 0 with fallback white views and default sampler.
        engine.write_image_slot(
            0,
            white_view_2d,
            white_view_cube,
            white_view_3d,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        engine.write_sampler_slot(0, default_sampler, vk::Sampler::null());

        Ok(engine)
    }

    /// Returns a shared handle to the thread-safe [`DrawPipeBuilder`] for
    /// background compilation workers.
    #[must_use]
    pub fn pipe_builder(&self) -> Arc<DrawPipeBuilder> {
        Arc::clone(&self.builder)
    }

    /// Updates forced texture anisotropy (`1..=16`).
    pub fn set_anisotropy(&mut self, aniso: u8) {
        let clamped = aniso.clamp(1, 16);
        if self.anisotropy != clamped {
            self.anisotropy = clamped;
            self.state_gen = self.state_gen.wrapping_add(1);
        }
    }

    /// Returns the configured forced texture anisotropy.
    #[inline]
    #[must_use]
    pub const fn anisotropy(&self) -> u8 {
        self.anisotropy
    }

    /// Replaces the entire draw state.
    pub fn cmd_state(&mut self, st: &HleCmdState) {
        self.state = *st;
        self.st_valid = true;
        self.state_gen = self.state_gen.wrapping_add(1);
    }

    /// Applies an incremental partial state update.
    pub fn cmd_state_part(&mut self, part: &HleCmdStatePart) {
        self.state.apply_part(part);
        self.st_valid = true;
        self.state_gen = self.state_gen.wrapping_add(1);
    }

    /// Returns `true` when this device satisfies all capability requirements for
    /// uber-shader interpreter pipelines (`gpl && bindless && vids`,
    /// `!NO_INTERP`, and `uber_set_index < maxBoundDescriptorSets`).
    #[must_use]
    pub fn interpreters_available(&self, gpl: &GplCache) -> bool {
        let caps = self.dev.caps();
        gpl.is_enabled()
            && !self.dev.quirks().contains(GpuQuirks::NO_INTERP)
            && caps.bindless
            && caps.vids
            && (self.builder.uber_set_index + 1)
                <= self.dev.props().limits.max_bound_descriptor_sets
    }

    /// Registers decoded vertex shader microcode for `vsh.hash`.
    pub fn cmd_vsh(&mut self, vsh: &HleCmdVsh) {
        let writes_back = !ffhw_is(&vsh.slots) && vsh_writes_back(&vsh.slots);
        self.vsh_back.insert(vsh.hash, writes_back);
        self.vsh_progs.insert(vsh.hash, vsh.slots.to_vec());
    }

    /// Updates whether a hardware visibility-test occlusion query is currently open.
    #[inline]
    pub fn set_vis_open(&mut self, open: bool) {
        self.vis_open = open;
    }

    /// Resets per-frame-slot cursors for frame `slot` and advances deferred
    /// retirement counters for full non-bindless descriptor-set generations.
    pub fn begin_slot(&mut self, slot: usize) {
        self.dyn_slot = slot % FRAMES_IN_FLIGHT;
        self.dyn_off = (self.dyn_slot as u64) * DYN_RING_SLOT_BYTES;
        self.stage_off = (self.dyn_slot as u64) * STAGE_BUF_SLOT_BYTES;
        self.const_cache.clear();
        self.uber_cfg_cache.clear();
        for ff in &mut self.fixed_frames {
            if ff.retire > 0 {
                ff.retire -= 1;
                if ff.retire == 0 {
                    ff.sets.clear();
                    ff.cur_pool = 0;
                    for &pool in &ff.pools {
                        // SAFETY: Every in-flight command buffer that could have
                        // bound sets from this generation has now completed.
                        unsafe {
                            let _ = self
                                .dev
                                .device()
                                .reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty());
                        }
                    }
                }
            }
        }
        self.fb_last = FbLast::default();
        if self.fb_pooled && self.fb_pools[self.dyn_slot] != vk::DescriptorPool::null() {
            // SAFETY: Previous GPU work for `self.dyn_slot` has completed.
            unsafe {
                let _ = self.dev.device().reset_descriptor_pool(
                    self.fb_pools[self.dyn_slot],
                    vk::DescriptorPoolResetFlags::empty(),
                );
            }
        }
        self.batcher.begin_slot(self.dyn_slot);
        self.state_dirty = true;
        self.bound_pipe = vk::Pipeline::null();
        self.bc_lost = false;
        self.more_valid = false;
    }

    /// Returns `true` when framebuffer-fetch / local-read Set 2 bindings are
    /// supported on the active device.
    #[inline]
    #[must_use]
    pub fn fbfetch_ready(&self) -> bool {
        self.dev.caps().fbfetch && (self.dev.khr_push_descriptor().is_some() || self.fb_pooled)
    }

    /// Returns the NV2A signed blend equation mode (`1` = `ADDSIGNED`, `2` =
    /// `REVSUBTRACTSIGNED`, `0` = none) regardless of `fbfetch` support.
    #[inline]
    #[must_use]
    pub fn signed_eq(&self) -> u8 {
        let op = self.state.rs[RS_BLENDOP];
        if self.state.rs[RS_ALPHABLENDENABLE] == 0 || (op != 0xF005 && op != 0xF006) {
            return 0;
        }
        if op == 0xF006 { 1 } else { 2 }
    }

    /// Returns the NV2A signed blend equation mode (`1` = `ADDSIGNED`, `2` =
    /// `REVSUBTRACTSIGNED`, `0` = none) when `fbfetch` is available.
    #[inline]
    #[must_use]
    pub fn signed_blend(&self) -> u8 {
        if self.fbfetch_ready() { self.signed_eq() } else { 0 }
    }

    fn passes_ok(&self, draw: &HleCmdDraw, rt_id: u32) -> bool {
        let rs = &self.state.rs;
        if rs[RS_ZENABLE] != 0 && rs[RS_ZWRITEENABLE] != 0 {
            return false;
        }
        if rs[RS_STENCILENABLE] != 0
            && (rs[RS_STENCILWRITEMASK] & 0xFF) != 0
            && (d3d_stencil_op(rs[RS_STENCILFAIL]) != vk::StencilOp::KEEP
                || d3d_stencil_op(rs[RS_STENCILZFAIL]) != vk::StencilOp::KEEP
                || d3d_stencil_op(rs[RS_STENCILPASS]) != vk::StencilOp::KEEP)
        {
            return false;
        }
        for &tid in draw.tex.iter().take(HLE_TSS_STAGES) {
            if tid == rt_id {
                return false;
            }
        }
        !self.dev.quirks().contains(GpuQuirks::STATE_AFTER_PIPELINE)
            && !self.dev.quirks().contains(GpuQuirks::VI_AFTER_PIPELINE)
            && !self.vis_open
    }

    fn sblend_two_pass(&self, surf_pool: &SurfPool, draw: &HleCmdDraw, rt_id: u32) -> bool {
        let Some(rt) = (rt_id != 0).then(|| surf_pool.get_surf(rt_id)).flatten() else {
            return false;
        };
        if !rt.aspect.contains(vk::ImageAspectFlags::COLOR)
            || !matches!(
                rt.vk_fmt,
                vk::Format::B8G8R8A8_UNORM
                    | vk::Format::R8G8B8A8_UNORM
                    | vk::Format::R8_UNORM
                    | vk::Format::R8G8_UNORM
            )
        {
            return false;
        }
        self.passes_ok(draw, rt_id)
    }

    fn fade_two_pass(&self, surf_pool: &SurfPool, draw: &HleCmdDraw, rt_id: u32) -> u8 {
        let rs = &self.state.rs;
        let sf = rs[RS_SRCBLEND];
        let df = rs[RS_DESTBLEND];
        let Some(rt) = (rt_id != 0).then(|| surf_pool.get_surf(rt_id)).flatten() else {
            return 0;
        };
        if rs[RS_BLENDOP] != 0x8006
            || !(0x8001..=0x8004).contains(&df)
            || (sf > 1 && !(0x300..=0x303).contains(&sf) && !(0x8001..=0x8004).contains(&sf))
            || draw.count > 6
            || !matches!(
                rt.vk_fmt,
                vk::Format::R5G6B5_UNORM_PACK16 | vk::Format::A1R5G5B5_UNORM_PACK16
            )
        {
            return 0;
        }
        if !self.passes_ok(draw, rt_id) {
            return 0;
        }
        if rt.vk_fmt == vk::Format::R5G6B5_UNORM_PACK16 { 5 } else { 7 }
    }

    fn volume_faces(rs: &[u32]) -> bool {
        if rs[RS_STENCILENABLE] == 0 || rs[RS_COLORWRITEENABLE] != 0 {
            return false;
        }
        for op_reg in [rs[RS_STENCILPASS], rs[RS_STENCILZFAIL]] {
            if matches!(
                d3d_stencil_op(op_reg),
                vk::StencilOp::INCREMENT_AND_CLAMP
                    | vk::StencilOp::DECREMENT_AND_CLAMP
                    | vk::StencilOp::INCREMENT_AND_WRAP
                    | vk::StencilOp::DECREMENT_AND_WRAP
                    | vk::StencilOp::INVERT
            ) {
                return true;
            }
        }
        false
    }

    fn vector_stages(rs: &[u32]) -> u32 {
        let modes = rs[crate::pb::kelvin::PS_TEXMODES];
        let inp = rs[crate::pb::kelvin::PS_INPUTTEX];
        let mut vec = 0u32;
        for s in 1..4usize {
            let m = (modes >> (5 * s)) & 0x1F;
            if matches!(
                m,
                PST_BUMPENVMAP | PST_BUMPENVMAP_LUM | PST_DOTPRODUCT | PST_DOT_ST
                    ..=PST_DPNDNT_GB | PST_DOT_RFLCT_SPEC_CONST
            ) {
                let src = match s {
                    3 => (inp >> 20) & 3,
                    2 => (inp >> 16) & 1,
                    _ => 0,
                };
                vec |= 1u32 << src;
            }
        }
        vec
    }

    fn tex_nearest(tss: &[u32]) -> u32 {
        let mut conv = 0u32;
        if (tss[TSS_MINFILTER] & 7) == 7 {
            let k = (tss[TSS_MINFILTER] >> 4) & 7;
            conv = (if k == 1 { 1u32 } else { 2u32 }) << TEX_CONV_SHIFT;
        }
        let near = if (tss[TSS_MAGFILTER] & 7) < 2 || (tss[TSS_MINFILTER] & 7) < 2 {
            TEX_NEAREST
        } else {
            0
        };
        near | conv
    }

    fn tex_noalpha(surf_pool: &SurfPool, id: u32) -> bool {
        let xf = surf_pool
            .get_tex(id)
            .map(|t| t.src_xfmt)
            .or_else(|| surf_pool.get_surf(id).map(|sf| sf.desc.xfmt))
            .unwrap_or(0);
        matches!(
            xf,
            crate::tex::XFMT_X8R8G8B8
                | crate::tex::XFMT_LIN_X8R8G8B8
                | crate::tex::XFMT_X1R5G5B5
                | crate::tex::XFMT_LIN_X1R5G5B5
        )
    }

    fn border_own(&self, surf_pool: &SurfPool, tss: &[u32], id: u32, depth: bool) -> Option<u32> {
        if !self.dev.caps().border_two
            || id == 0
            || depth
            || (tss[TSS_COLORKEYOP] & 3) != 0
            || ((tss[TSS_ADDRESSU] & 7) != 4
                && (tss[TSS_ADDRESSV] & 7) != 4
                && (tss[TSS_ADDRESSW] & 7) != 4)
        {
            return None;
        }
        let bc = tss[TSS_BORDERCOLOR];
        if bc == 0 || bc == 0xFF00_0000 || bc == 0xFFFF_FFFF {
            return None;
        }
        Some(if Self::tex_noalpha(surf_pool, id) { bc | 0xFF00_0000 } else { bc })
    }

    fn tex_surface(surf_pool: &SurfPool, id: u32, rt_id: u32) -> Option<&VkSurf> {
        if id == 0 || surf_pool.get_tex(id).is_some() {
            return None;
        }
        let s = surf_pool.get_surf(id)?;
        if s.image == vk::Image::null() || s.desc.parent != 0 || (id == rt_id && !s.general) {
            return None;
        }
        Some(s)
    }

    fn shadow_fmt(surf_pool: &SurfPool, id: u32) -> u8 {
        if id == 0 || surf_pool.get_tex(id).is_some() {
            return 0;
        }
        let Some(s) = surf_pool.get_surf(id) else {
            return 0;
        };
        if s.image == vk::Image::null() || s.aspect.contains(vk::ImageAspectFlags::COLOR) {
            return 0;
        }
        match s.desc.xfmt {
            crate::tex::XFMT_D16 | crate::tex::XFMT_LIN_D16 => 2,
            crate::tex::XFMT_F24S8
            | crate::tex::XFMT_LIN_F24S8
            | crate::tex::XFMT_F16
            | crate::tex::XFMT_LIN_F16 => 3,
            _ => 1,
        }
    }

    fn sample_swz(s: &VkSurf) -> u32 {
        if s.vk_fmt == vk::Format::R8_UNORM {
            1
        } else if s.is_x_alpha() {
            2
        } else if s.is_l16() {
            4
        } else if s.vk_fmt == vk::Format::R8G8_UNORM {
            3
        } else {
            0
        }
    }

    fn stage_swz(draw: &HleCmdDraw, st: usize, s: &VkSurf) -> u32 {
        let swz = Self::sample_swz(s);
        if swz == 0
            && (draw.tex_ord & hle_draw_ord_xa(st)) != 0
            && s.vk_fmt == vk::Format::B8G8R8A8_UNORM
        {
            2
        } else {
            swz
        }
    }

    fn stage_ord(draw: &HleCmdDraw, st: usize) -> u32 {
        ((draw.tex_ord >> (2 * st)) & 3)
            | if (draw.tex_ord & hle_draw_ord_xa(st)) != 0 { SURF_ORD_XA } else { 0 }
    }

    fn swz_components(swz: u32) -> vk::ComponentMapping {
        match swz {
            1 => vk::ComponentMapping {
                r: vk::ComponentSwizzle::R,
                g: vk::ComponentSwizzle::R,
                b: vk::ComponentSwizzle::R,
                a: vk::ComponentSwizzle::ONE,
            },
            2 => vk::ComponentMapping {
                r: vk::ComponentSwizzle::IDENTITY,
                g: vk::ComponentSwizzle::IDENTITY,
                b: vk::ComponentSwizzle::IDENTITY,
                a: vk::ComponentSwizzle::ONE,
            },
            3 => vk::ComponentMapping {
                r: vk::ComponentSwizzle::R,
                g: vk::ComponentSwizzle::G,
                b: vk::ComponentSwizzle::R,
                a: vk::ComponentSwizzle::G,
            },
            4 => vk::ComponentMapping {
                r: vk::ComponentSwizzle::ONE,
                g: vk::ComponentSwizzle::G,
                b: vk::ComponentSwizzle::R,
                a: vk::ComponentSwizzle::ONE,
            },
            _ => vk::ComponentMapping::default(),
        }
    }

    #[inline]
    fn tapped(draw: &HleCmdDraw, st: usize) -> bool {
        ((draw.taps >> st) & 1) != 0 || (draw.taps & hle_draw_tap1(st)) != 0
    }

    fn tap_source<'a>(
        &self,
        surf_pool: &'a SurfPool,
        draw: &HleCmdDraw,
        st: usize,
        rt_id: u32,
    ) -> Option<&'a VkSurf> {
        if !Self::tapped(draw, st) || ((draw.tex_ord >> (2 * st)) & 3) != 0 {
            return None;
        }
        let rt = surf_pool.get_surf(rt_id)?;
        let own = draw.tex[st] == rt_id
            && ((draw.taps >> st) & 1) != 0
            && surf_pool.get_tex(rt_id).is_none()
            && self.st_valid
            && (self.state.rs[RS_COLORWRITEENABLE] & 0x00FF_FFFF) == 0;
        let ts = if own { rt } else { Self::tex_surface(surf_pool, draw.tex[st], rt_id)? };
        if ts.image == vk::Image::null()
            || ts.scale <= 1
            || ts.general
            || ts.nlevels > 1
            || ts.desc.parent != 0
            || !ts.aspect.contains(vk::ImageAspectFlags::COLOR)
            || ts.scaled_w < ts.scale
            || ts.scaled_h < ts.scale
            || (rt.scale != 1 && !own)
        {
            return None;
        }
        Some(ts)
    }

    fn gc_find(&self, ts: &VkSurf, swz: u32) -> Option<usize> {
        let gw = ts.scaled_w / ts.scale;
        let gh = ts.scaled_h / ts.scale;
        self.gcopies.iter().position(|g| {
            g.src == ts.id
                && g.image != vk::Image::null()
                && g.fmt == ts.vk_fmt
                && g.w == gw
                && g.h == gh
                && g.swz == swz
        })
    }

    fn gc_cur(
        &self,
        surf_pool: &SurfPool,
        draw: &HleCmdDraw,
        st: usize,
        rt_id: u32,
    ) -> Option<usize> {
        let ts = self.tap_source(surf_pool, draw, st, rt_id)?;
        let idx = self.gc_find(ts, Self::stage_swz(draw, st, ts))?;
        (self.gcopies[idx].wgen == ts.written_gen).then_some(idx)
    }

    fn gc_forget(&mut self, id: u32) {
        for g in &mut self.gcopies {
            if g.src == id {
                g.src = 0;
                g.wgen = 0;
            }
        }
    }

    fn gc_entry(&mut self, ts: &VkSurf, swz: u32, retire: &mut RetireQueue) -> Option<usize> {
        if let Some(i) = self.gc_find(ts, swz) {
            return Some(i);
        }
        let w = ts.scaled_w / ts.scale;
        let h = ts.scaled_h / ts.scale;
        let fmt = ts.vk_fmt;

        // Reuse an unused entry of matching (fmt, w, h, swz).
        if let Some(i) = self.gcopies.iter().position(|g| {
            g.src == 0
                && g.image != vk::Image::null()
                && g.fmt == fmt
                && g.w == w
                && g.h == h
                && g.swz == swz
        }) {
            self.gcopies[i].src = ts.id;
            self.gcopies[i].wgen = 0;
            return Some(i);
        }

        let pick = if self.gcopies.len() < GCOPY_MAX {
            None
        } else {
            // Evict least-recently-used entry.
            let mut lru = 0usize;
            for j in 1..self.gcopies.len() {
                if self.gcopies[j].used < self.gcopies[lru].used {
                    lru = j;
                }
            }
            let g = &mut self.gcopies[lru];
            if g.fmt == fmt && g.w == w && g.h == h && g.swz == swz && g.image != vk::Image::null()
            {
                g.src = ts.id;
                g.wgen = 0;
                return Some(lru);
            }
            if g.image != vk::Image::null() {
                if g.sview != vk::ImageView::null() && g.sview != g.view {
                    retire.retire_parked(0, crate::vk::retire::RetiredResource::ImageView(g.sview));
                }
                retire.retire_parked(
                    0,
                    crate::vk::retire::RetiredResource::Image {
                        image: g.image,
                        view: g.view,
                        memory: g.mem,
                    },
                );
                self.retiring_tex_slots.push_back((0, g.slot));
            }
            Some(lru)
        };

        let slot = self.alloc_tex_slot()?;
        let Ok((image, mem, view, sview)) = create_gcopy_image(&self.dev, w, h, fmt, swz) else {
            self.free_tex_slots.push(slot);
            return None;
        };
        self.write_image_slot(
            slot,
            sview,
            vk::ImageView::null(),
            vk::ImageView::null(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        let entry = GCopyEntry {
            src: ts.id,
            wgen: 0,
            used: 0,
            fmt,
            w,
            h,
            swz,
            image,
            mem,
            view,
            sview,
            layout: vk::ImageLayout::UNDEFINED,
            slot,
        };
        if let Some(idx) = pick {
            self.gcopies[idx] = entry;
            Some(idx)
        } else {
            self.gcopies.push(entry);
            Some(self.gcopies.len() - 1)
        }
    }

    /// Returns `true` when any sampled render-target surface or multi-tap
    /// guest-resolution copy requires pre-pass transitions or downsampling.
    #[must_use]
    pub fn tex_needs_prep(&self, surf_pool: &SurfPool, draw: &HleCmdDraw, rt_id: u32) -> bool {
        let zsnap_ds = self.active_zsnap.map_or(0, |(id, _)| id);
        for st in 0..HLE_TSS_STAGES {
            if draw.tex[st] != zsnap_ds
                && let Some(s) = Self::tex_surface(surf_pool, draw.tex[st], rt_id)
            {
                let needs = if s.general {
                    surf_pool.surf_read_pending(s.id, rt_id)
                } else {
                    s.layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                };
                if needs {
                    return true;
                }
            }
            if Self::tapped(draw, st)
                && self.tap_source(surf_pool, draw, st, rt_id).is_some()
                && self.gc_cur(surf_pool, draw, st, rt_id).is_none()
            {
                return true;
            }
        }
        false
    }

    /// Prepares sampled render targets and multi-tap guest-resolution copies
    /// outside an active render pass.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording on `self.dev` outside an active render pass.
    pub unsafe fn tex_prep(
        &mut self,
        req: &mut TexPrepReq<'_>,
        cmd: vk::CommandBuffer,
        draw: &HleCmdDraw,
        rt_id: u32,
    ) {
        let dev = Arc::clone(&self.dev);
        for st in 0..HLE_TSS_STAGES {
            let ts_info = self
                .tap_source(req.surf_pool, draw, st, rt_id)
                .filter(|ts| ts.layout != vk::ImageLayout::UNDEFINED)
                .cloned();
            if let Some(ts) = ts_info
                && let Some(idx) = self.gc_entry(&ts, Self::stage_swz(draw, st, &ts), req.retire)
                && self.gcopies[idx].wgen != ts.written_gen
            {
                let (g_img, g_old, g_view, g_fmt, g_w, g_h) = {
                    let g = &self.gcopies[idx];
                    (g.image, g.layout, g.view, g.fmt, g.w, g.h)
                };
                let sub = ImageSubRange {
                    aspect: vk::ImageAspectFlags::COLOR,
                    base_level: 0,
                    level_count: 1,
                    base_layer: 0,
                    layer_count: 1,
                };
                // SAFETY: Outside a render pass with valid images.
                unsafe {
                    cmd_transition_subrange(
                        &dev,
                        req.compat,
                        cmd,
                        g_img,
                        g_old,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        sub,
                    );
                }
                let env = ZReadEnv { dev: &dev, compat: req.compat, compiler: req.compiler };
                let box_req = BoxDownReq {
                    slot: req.slot,
                    submit_seq: req.submit_seq,
                    src_id: ts.id,
                    dst_view: g_view,
                    dst_fmt: g_fmt,
                    width: g_w,
                    height: g_h,
                };
                // SAFETY: Outside a render pass.
                let ok =
                    unsafe { req.zread.record_box_down(&env, cmd, req.surf_pool, box_req) }.is_ok();
                // SAFETY: Transitioning guest copy to shader read-only.
                unsafe {
                    cmd_transition_subrange(
                        &dev,
                        req.compat,
                        cmd,
                        g_img,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        sub,
                    );
                }
                self.gcopies[idx].layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                self.gcopies[idx].wgen = if ok { ts.written_gen } else { 0 };
                self.gcopies[idx].used = req.submit_seq + 1;
                self.state_lost();
            }
        }
        let zsnap_ds = self.active_zsnap.map_or(0, |(id, _)| id);
        for &tid in draw.tex.iter().take(HLE_TSS_STAGES) {
            if tid == zsnap_ds {
                continue;
            }
            let sid = Self::tex_surface(req.surf_pool, tid, rt_id).map(|s| s.id);
            if let Some(id) = sid {
                // SAFETY: Outside a render pass.
                unsafe {
                    req.surf_pool.transition_surf(
                        &dev,
                        req.compat,
                        cmd,
                        id,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    );
                }
            }
        }
    }

    fn part_of_target(surf_pool: &SurfPool, draw: &HleCmdDraw, st: usize, rt_id: u32) -> bool {
        if ((draw.tex_lin >> st) & 1) == 0 {
            return false;
        }
        let Some(rt) = surf_pool.get_surf(rt_id) else {
            return false;
        };
        let w = (draw.tex_rect[st] >> 16) & 0x1FFF;
        let h = draw.tex_rect[st] & 0x1FFF;
        w != 0 && h != 0 && (w < rt.desc.w || h < rt.desc.h)
    }

    fn snap_ok(surf_pool: &SurfPool, rt_id: u32) -> bool {
        surf_pool.get_surf(rt_id).is_some_and(|rt| {
            rt.image != vk::Image::null()
                && !rt.general
                && rt.desc.parent == 0
                && rt.aspect.contains(vk::ImageAspectFlags::COLOR)
        })
    }

    fn psh_mode_samples(mode: u32) -> bool {
        !matches!(mode, PST_NONE | PST_PASSTHRU | PST_CLIPPLANE | PST_DOTPRODUCT)
    }

    /// Returns `true` when texture reads in the current pixel state can affect
    /// color output, discard, or fragment depth.
    fn reads_show(&self) -> bool {
        let rs = &self.state.rs;
        if rs[RS_COLORWRITEENABLE] != 0 || rs[RS_ALPHATESTENABLE] != 0 {
            return true;
        }
        let tex_modes = rs[crate::pb::kelvin::PS_TEXMODES];
        for (st, tss_stage) in self.state.tss.iter().enumerate().take(HLE_TSS_STAGES) {
            if tss_stage[TSS_ALPHAKILL] != 0
                || (tss_stage[TSS_COLORKEYOP] & 3) != 0
                || ((tex_modes >> (5 * st)) & 0x1F) == crate::shader::psh::PST_DOT_ZW
            {
                return true;
            }
        }
        false
    }

    /// Returns `0` if no depth self-sampling snapshot is needed, `1` if the
    /// existing depth snapshot matches `ds.written_gen` and can be reused, or
    /// `2` if a fresh copy of `ds_id` must be taken outside the render pass.
    #[must_use]
    pub fn zsnap_needed(&self, surf_pool: &SurfPool, draw: &HleCmdDraw, ds_id: u32) -> u8 {
        if ds_id == 0 || !self.st_valid || self.state.psh == 0 || !self.reads_show() {
            return 0;
        }
        let tex_modes = self.state.rs[crate::pb::kelvin::PS_TEXMODES];
        let mut hit = false;
        for (st, &tex_id) in draw.tex.iter().enumerate().take(HLE_TSS_STAGES) {
            let mode = (tex_modes >> (5 * st)) & 0x1F;
            if tex_id == ds_id && Self::psh_mode_samples(mode) {
                hit = true;
                break;
            }
        }
        if !hit || surf_pool.get_tex(ds_id).is_some() {
            return 0;
        }
        let Some(ds) = surf_pool.get_surf(ds_id) else {
            return 0;
        };
        if ds.image == vk::Image::null()
            || ds.general
            || ds.desc.parent != 0
            || ds.aspect.contains(vk::ImageAspectFlags::COLOR)
        {
            return 0;
        }
        if let Some(idx) = self.zsnap_cur
            && let Some(entry) = self.snaps.get(idx)
            && entry.is_depth
            && entry.w == ds.scaled_w
            && entry.h == ds.scaled_h
            && entry.fmt == ds.vk_fmt
            && entry.wgen == ds.written_gen
        {
            1
        } else {
            2
        }
    }

    /// Reuses the cached depth snapshot for `ds_id` (when [`Self::zsnap_needed`]
    /// returned `1`).
    pub fn reuse_zsnap(&mut self, ds_id: u32) {
        if let Some(idx) = self.zsnap_cur
            && let Some(entry) = self.snaps.get(idx)
        {
            self.active_zsnap = Some((ds_id, entry.slot));
        }
    }

    /// Returns `true` when any sampled texture stage reads the active color
    /// render target and can be served via a pre-draw snapshot copy.
    #[must_use]
    pub fn need_snap(&self, surf_pool: &SurfPool, draw: &HleCmdDraw, rt_id: u32) -> bool {
        if rt_id == 0 || !self.st_valid || !self.reads_show() {
            return false;
        }
        if self.state.psh == 0 {
            let first = if self.state.rs[RS_POINTSPRITEENABLE] != 0 { FF_SPRITE_STAGE } else { 0 };
            let mut hits = false;
            for s in first..FF_STAGES {
                if self.state.tss[s][TSS_COLOROP] <= 1 {
                    break;
                }
                if draw.tex[s] == rt_id {
                    hits = true;
                    break;
                }
            }
            return hits && surf_pool.get_tex(rt_id).is_none() && Self::snap_ok(surf_pool, rt_id);
        }
        let mut m = 0u8;
        let tex_modes = self.state.rs[crate::pb::kelvin::PS_TEXMODES];
        for s in 0..HLE_TSS_STAGES {
            let mode = (tex_modes >> (5 * s)) & 0x1F;
            if draw.tex[s] == rt_id
                && Self::psh_mode_samples(mode)
                && self.gc_cur(surf_pool, draw, s, rt_id).is_none()
            {
                m |= 1u8 << s;
            }
        }
        if m == 0 || surf_pool.get_tex(rt_id).is_some() || !Self::snap_ok(surf_pool, rt_id) {
            return false;
        }
        (m & !self.fb_stages(surf_pool, draw, rt_id)) != 0
    }

    /// Returns the bitmask of texture stages (plus `0x10` for signed blend)
    /// that read the current color render target via input attachment (`uFb`).
    #[must_use]
    pub fn fb_stages(&self, surf_pool: &SurfPool, draw: &HleCmdDraw, rt_id: u32) -> u8 {
        if !self.fbfetch_ready() || rt_id == 0 || !self.st_valid {
            return 0;
        }
        if self.signed_blend() != 0 && !self.sblend_two_pass(surf_pool, draw, rt_id) {
            let is_color = surf_pool
                .get_surf(rt_id)
                .is_some_and(|rt| rt.aspect.contains(vk::ImageAspectFlags::COLOR));
            return if is_color { 0x10 } else { 0 };
        }
        // Fast reject: almost no draws sample the active render target itself.
        if draw.tex[0] != rt_id
            && draw.tex[1] != rt_id
            && draw.tex[2] != rt_id
            && draw.tex[3] != rt_id
        {
            return 0;
        }
        let is_color = surf_pool
            .get_surf(rt_id)
            .is_some_and(|rt| rt.aspect.contains(vk::ImageAspectFlags::COLOR));
        if !is_color {
            return 0;
        }
        if self.state.psh == 0 {
            let first = if self.state.rs[RS_POINTSPRITEENABLE] != 0 { FF_SPRITE_STAGE } else { 0 };
            let mut m = 0u8;
            for s in first..FF_STAGES {
                if self.state.tss[s][TSS_COLOROP] <= 1 {
                    break;
                }
                if draw.tex[s] == rt_id && !Self::part_of_target(surf_pool, draw, s, rt_id) {
                    m |= 1u8 << (s - first);
                }
            }
            return if m != 0
                && surf_pool.get_tex(rt_id).is_none()
                && !Self::snap_ok(surf_pool, rt_id)
            {
                m
            } else {
                0
            };
        }
        let tex_modes = self.state.rs[crate::pb::kelvin::PS_TEXMODES];
        let mut m = 0u8;
        for s in 0..HLE_TSS_STAGES {
            let mode = (tex_modes >> (5 * s)) & 0x1F;
            if draw.tex[s] == rt_id
                && (mode == PST_PROJECT2D || mode == PST_PROJECT3D)
                && !Self::part_of_target(surf_pool, draw, s, rt_id)
            {
                m |= 1u8 << s;
            }
        }
        if m != 0 && (surf_pool.get_tex(rt_id).is_some() || !Self::snap_ok(surf_pool, rt_id)) {
            m
        } else {
            0
        }
    }

    /// Returns `FB_ZEQ24` / `FB_ZEQ16` when an EQUAL non-writing depth pass
    /// should read the stored depth attachment via `uZ`.
    #[must_use]
    pub fn zeq_mode(&self, surf_pool: &SurfPool, draw: &HleCmdDraw, ds_id: u32) -> u8 {
        let rs = &self.state.rs;
        if !self.fbfetch_ready()
            || !self.st_valid
            || !self.dev.quirks().contains(GpuQuirks::EQ_DEPTH_STEP)
            || ds_id == 0
            || rs[RS_ZENABLE] == 0
            || rs[RS_ZWRITEENABLE] != 0
            || rs[RS_ZFUNC] != 0x0202
            || rs[RS_SOLIDOFFSETENABLE] != 0
            || draw.prim < 3
        {
            return 0;
        }
        let Some(ds) = surf_pool.get_surf(ds_id) else {
            return 0;
        };
        if ds.desc.parent != 0 || !ds.aspect.contains(vk::ImageAspectFlags::DEPTH) || !ds.zin {
            return 0;
        }
        match ds.vk_fmt {
            vk::Format::D24_UNORM_S8_UINT | vk::Format::X8_D24_UNORM_PACK32 => FB_ZEQ24,
            vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => FB_ZEQ16,
            _ => 0,
        }
    }

    /// Sets the active `FB_ZEQ*` bits for the upcoming draw call.
    pub fn set_active_zeq(&mut self, zeq: u8) {
        self.active_zeq = zeq;
    }

    /// Returns `true` if the current draw state writes either depth or stencil
    /// to depth-stencil surface `ds`.
    #[must_use]
    pub fn depth_or_stencil_written(&self, has_stencil: bool) -> bool {
        if !self.st_valid {
            return false;
        }
        let rs = &self.state.rs;
        let zw = rs[RS_ZENABLE] != 0 && rs[RS_ZWRITEENABLE] != 0;
        let sw = has_stencil
            && rs[RS_STENCILENABLE] != 0
            && (rs[RS_STENCILWRITEMASK] & 0xFF) != 0
            && (d3d_stencil_op(rs[RS_STENCILFAIL]) != vk::StencilOp::KEEP
                || d3d_stencil_op(rs[RS_STENCILZFAIL]) != vk::StencilOp::KEEP
                || d3d_stencil_op(rs[RS_STENCILPASS]) != vk::StencilOp::KEEP);
        zw || sw
    }

    /// Binds Set 2 (`uFb` and/or `uZ` input attachments) with a by-region
    /// attachment-to-input-attachment barrier inside the active render pass.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording inside an active dynamic render pass where `rt`
    /// and/or `ds` are bound in `RENDERING_LOCAL_READ_KHR` or `GENERAL`.
    pub unsafe fn fb_bind(
        &mut self,
        compat: &CompatRender,
        cmd: vk::CommandBuffer,
        rt: Option<(vk::ImageView, vk::ImageLayout)>,
        ds: Option<(vk::ImageView, vk::ImageLayout)>,
        zbar: bool,
    ) {
        // Flush any queued batched draws before the by-region dependency so
        // their attachment writes are ordered before `subpassLoad` reads.
        // SAFETY: `cmd` is recording inside an active render pass on `self.dev`.
        unsafe {
            let _ = self.batcher.flush(&self.dev, cmd);
        }
        let mut mbar = [vk::MemoryBarrier2::default(); 2];
        let mut nb = 0usize;
        if rt.is_some() {
            mbar[nb] = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::INPUT_ATTACHMENT_READ);
            nb += 1;
        }
        if ds.is_some() && zbar {
            mbar[nb] = vk::MemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::INPUT_ATTACHMENT_READ);
            nb += 1;
        }
        if nb > 0 {
            let dep = vk::DependencyInfo::default()
                .dependency_flags(vk::DependencyFlags::BY_REGION)
                .memory_barriers(&mbar[..nb]);
            // SAFETY: Valid by-region barrier inside dynamic rendering.
            unsafe {
                compat.pipeline_barrier2(&self.dev, cmd, &dep);
            }
        }
        let mut img_infos = [vk::DescriptorImageInfo::default(); 2];
        let mut nw = 0usize;
        let mut bindings = [0u32; 2];
        if let Some((view, layout)) = rt {
            img_infos[nw] = vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: view,
                image_layout: layout,
            };
            bindings[nw] = 0;
            nw += 1;
        }
        if let Some((view, layout)) = ds {
            img_infos[nw] = vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: view,
                image_layout: layout,
            };
            bindings[nw] = 1;
            nw += 1;
        }
        if nw == 0 {
            return;
        }
        if let Some(pd) = self.dev.khr_push_descriptor() {
            let mut writes = Vec::with_capacity(nw);
            for i in 0..nw {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_binding(bindings[i])
                        .descriptor_type(vk::DescriptorType::INPUT_ATTACHMENT)
                        .image_info(&img_infos[i..=i]),
                );
            }
            // SAFETY: `pipe_layout` includes `set2_layout` with `PUSH_DESCRIPTOR_KHR`.
            unsafe {
                pd.cmd_push_descriptor_set(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.builder.pipe_layout,
                    2,
                    &writes,
                );
            }
        } else if self.fb_pooled && self.fb_pools[self.dyn_slot] != vk::DescriptorPool::null() {
            let rv = rt.map_or(vk::ImageView::null(), |x| x.0);
            let rl = rt.map_or(vk::ImageLayout::UNDEFINED, |x| x.1);
            let zv = ds.map_or(vk::ImageView::null(), |x| x.0);
            let zl = ds.map_or(vk::ImageLayout::UNDEFINED, |x| x.1);
            let set = if self.fb_last.set != vk::DescriptorSet::null()
                && self.fb_last.rt == rv
                && self.fb_last.z == zv
                && self.fb_last.rl == rl
                && self.fb_last.zl == zl
            {
                self.fb_last.set
            } else {
                let layouts = [self.builder.set2_layout];
                let ai = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.fb_pools[self.dyn_slot])
                    .set_layouts(&layouts);
                // SAFETY: Valid pool and layout on `self.dev`.
                let Ok(sets) = (unsafe { self.dev.device().allocate_descriptor_sets(&ai) }) else {
                    return;
                };
                let s = sets[0];
                let mut writes = Vec::with_capacity(nw);
                for i in 0..nw {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(s)
                            .dst_binding(bindings[i])
                            .descriptor_type(vk::DescriptorType::INPUT_ATTACHMENT)
                            .image_info(&img_infos[i..=i]),
                    );
                }
                // SAFETY: Fresh descriptor set allocated from the current slot's pool.
                unsafe {
                    self.dev.device().update_descriptor_sets(&writes, &[]);
                }
                self.fb_last = FbLast { set: s, rt: rv, z: zv, rl, zl };
                s
            };
            // SAFETY: Valid pooled descriptor set for the active frame slot.
            unsafe {
                self.dev.device().cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.builder.pipe_layout,
                    2,
                    &[set],
                    &[],
                );
            }
        }
    }

    /// Marks command-buffer pipeline and dynamic state dirty (called after
    /// external fullscreen passes such as gamma, zread, or masked clears).
    pub fn state_lost(&mut self) {
        self.state_dirty = true;
        self.depth_dirty = true;
        self.bound_pipe = vk::Pipeline::null();
    }

    /// Forces descriptor set 0 to be re-bound before the next draw (required
    /// after `vkCmdClearAttachments` on drivers such as MoltenVK that clobber
    /// set 0).
    pub fn set0_lost(&mut self) {
        self.bound_dyn.set0 = (vk::PipelineLayout::null(), vk::DescriptorSet::null());
    }

    /// Forces depth and stencil dynamic state to be re-recorded at the start of
    /// the next draw in a freshly begun pass (`GpuQuirks::DEPTH_AFTER_PASS`).
    pub fn depth_lost(&mut self) {
        self.depth_dirty = true;
    }

    /// Resets `HleCmdDrawMore` continuation tracking (called before a fresh
    /// head draw or pass break).
    pub fn more_reset(&mut self) {
        self.more_valid = false;
    }

    /// Shifts `more_vfirst` after a `DrawMore` slow-path head draw rebased the
    /// vertex buffers by `delta`.
    pub fn more_rebase(&mut self, delta: i32) {
        self.more_vfirst = self.more_vfirst.wrapping_sub(delta as u32);
    }

    /// Returns `true` when both depth testing and stencil testing are disabled
    /// in the current draw state (allowing deferred `ZWrite` passes to wait).
    #[must_use]
    pub const fn depth_unused(&self) -> bool {
        self.st_valid && self.state.rs[RS_ZENABLE] == 0 && self.state.rs[RS_STENCILENABLE] == 0
    }

    /// Returns `true` when the next draw runs without hardware LRZ (disabled
    /// depth test, non-monotonic depth compare op, or stencil depth-fail write).
    #[must_use]
    pub const fn lrz_off(&self) -> bool {
        let rs = &self.state.rs;
        if !self.st_valid
            || rs[RS_ZENABLE] == 0
            || (rs[RS_STENCILENABLE] != 0
                && d3d_stencil_op(rs[RS_STENCILZFAIL]).as_raw() != vk::StencilOp::KEEP.as_raw())
        {
            return true;
        }
        !matches!(
            d3d_compare_op(rs[RS_ZFUNC]),
            vk::CompareOp::LESS
                | vk::CompareOp::LESS_OR_EQUAL
                | vk::CompareOp::GREATER
                | vk::CompareOp::GREATER_OR_EQUAL
        )
    }

    /// Returns cumulative `(vertices_drawn, pipelines_bound)`.
    #[inline]
    #[must_use]
    pub const fn draw_counts(&self) -> (u64, u64) {
        (self.verts_drawn, self.pipes_bound)
    }

    /// Returns cumulative strip-batcher statistics.
    #[inline]
    #[must_use]
    pub fn batch_stats(&self) -> BatchStats {
        self.batcher.stats()
    }

    /// Flushes any pending batched strip draw on `cmd`.
    ///
    /// # Safety
    ///
    /// `cmd` must still be inside the render pass where the pending batch began.
    pub unsafe fn flush_batch(&mut self, cmd: vk::CommandBuffer) {
        // SAFETY: Forwarding to `StripBatcher::flush`.
        unsafe {
            let _ = self.batcher.flush(&self.dev, cmd);
        }
    }

    /// Installs a prebuilt pipeline into the cache.
    pub fn insert_prebuilt(&mut self, hash: u64, pipe: vk::Pipeline) {
        if pipe != vk::Pipeline::null() {
            self.pipelines.insert(hash, pipe);
        }
    }

    /// Drains finished background builds from `pipe_async` at frame boundaries
    /// (in Hybrid mode, only when `swap_count` advances so every pass of a
    /// program uses the same vertex path within a single frame).
    pub fn drain_async(&mut self, pipe_async: &PipeAsync, pcache: &PipelineCache, swap_count: u64) {
        let is_hybrid = pipe_async.mode() == crate::vk::pipeasync::PipeMode::Hybrid;
        if is_hybrid && swap_count == self.uber_swap {
            return;
        }
        if is_hybrid {
            self.uber_swap = swap_count;
        }
        while let Some(done) = pipe_async.take_done() {
            let vsh_tag = self.pending_async.remove(&done.hash);
            if let Some(vt) = vsh_tag
                && let Some(cnt) = self.uber_vpend.get_mut(&vt)
            {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.uber_vpend.remove(&vt);
                }
            }
            if done.result == PipeBuildResult::Ok && done.pipeline != vk::Pipeline::null() {
                self.pipelines.insert(done.hash, done.pipeline);
                self.uber_only.remove(&done.hash);
                if let Some(recipe) = done.recipe {
                    pcache.record_recipe(recipe);
                }
            } else if is_hybrid {
                // Keep drawing through the uber interpreter if specialized build failed.
                self.uber_only.insert(done.hash);
            } else {
                self.failed_pipes.insert(done.hash);
            }
        }
    }

    /// Transitions and clears the 1x1 fallback white images once before the
    /// first draw command is recorded.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording on `self.dev` outside an active render pass.
    pub unsafe fn ensure_dummies_init(&mut self, cmd: vk::CommandBuffer, compat: &CompatRender) {
        if self.dummies_ready {
            return;
        }
        let white = vk::ClearColorValue { float32: [1.0, 1.0, 1.0, 1.0] };
        for (img, layers) in
            [(self.white_img, 1u32), (self.white_cube_img, 6u32), (self.white_3d_img, 1u32)]
        {
            if img == vk::Image::null() {
                continue;
            }
            let sub = ImageSubRange {
                aspect: vk::ImageAspectFlags::COLOR,
                base_level: 0,
                level_count: 1,
                base_layer: 0,
                layer_count: layers,
            };
            let range = [vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: layers,
            }];
            // SAFETY: Caller guarantees `cmd` is recording outside a render pass.
            unsafe {
                cmd_transition_subrange(
                    &self.dev,
                    compat,
                    cmd,
                    img,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    sub,
                );
                self.dev.device().cmd_clear_color_image(
                    cmd,
                    img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &white,
                    &range,
                );
                cmd_transition_subrange(
                    &self.dev,
                    compat,
                    cmd,
                    img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    sub,
                );
            }
        }
        self.dummies_ready = true;
    }

    /// Stamps any parked retired bindless texture and sampler slots with
    /// submission `value`.
    pub fn stamp_retired_slots(&mut self, value: u64) {
        for (after, _) in &mut self.retiring_tex_slots {
            if *after == 0 {
                *after = value;
            }
        }
        for (after, _, _, _) in &mut self.retiring_smps {
            if *after == 0 {
                *after = value;
            }
        }
    }

    /// Reclaims retired bindless texture slots and destroys retired samplers
    /// whose GPU submissions have completed (`after <= completed`).
    pub fn reap_slots(&mut self, completed: u64) {
        self.last_completed = self.last_completed.max(completed);
        while let Some(&(after, slot)) = self.retiring_tex_slots.front() {
            if after == 0 || after > completed {
                break;
            }
            self.retiring_tex_slots.pop_front();
            self.free_tex_slots.push(slot);
        }
        let d = self.dev.device();
        while let Some(&(after, slot, smp, white)) = self.retiring_smps.front() {
            if after == 0 || after > completed {
                break;
            }
            self.retiring_smps.pop_front();
            if smp != vk::Sampler::null() {
                // SAFETY: Submission `after` completed on the GPU, so `smp` is
                // no longer referenced by any in-flight command buffer.
                unsafe {
                    d.destroy_sampler(smp, None);
                }
            }
            if white != vk::Sampler::null() {
                // SAFETY: Submission `after` completed on the GPU, so `white` is
                // no longer referenced by any in-flight command buffer.
                unsafe {
                    d.destroy_sampler(white, None);
                }
            }
            self.free_smp_slots.push(slot);
        }
    }

    /// Returns `true` when the bindless texture slot table has no immediately
    /// free slots left and on-demand reaping of completed retired textures is
    /// needed.
    #[inline]
    #[must_use]
    pub fn tex_slots_low(&self) -> bool {
        self.free_tex_slots.is_empty() && self.next_tex_slot >= MAX_IMAGES
    }

    /// Removes any bindless slot mapping for destroyed or replaced texture `id`.
    pub fn forget_texture(&mut self, id: u32) {
        if let Some(slot) = self.tex_slots.remove(&id) {
            self.retiring_tex_slots.push_back((0, slot));
        }
    }

    /// Removes all bindless slot mappings (across every byte-order variant) and
    /// guest-copy entries for destroyed or replaced surface `id`.
    pub fn forget_surface(&mut self, id: u32) {
        self.gc_forget(id);
        let keys: Vec<(u32, u32)> =
            self.surf_slots.keys().copied().filter(|&(sid, _)| sid == id).collect();
        for k in keys {
            if let Some(entry) = self.surf_slots.remove(&k) {
                self.retiring_tex_slots.push_back((0, entry.slot));
            }
        }
    }

    /// Clears every surface-derived descriptor slot, self-sampling snapshot,
    /// guest-resolution copy, and cached framebuffer descriptor set after the
    /// render-target pool has been destroyed (e.g. on a live render-scale
    /// change). When `clear_textures` is `true`, regular uploaded texture
    /// descriptor slots (`tex_slots`) are also cleared and reclaimed.
    ///
    /// # Safety
    ///
    /// The Vulkan device must be idle with no in-flight commands referencing
    /// any surface, texture, snapshot, or guest-copy image.
    pub unsafe fn reset_surface_descriptors(&mut self, clear_textures: bool) {
        let mut reclaim: Vec<u32> = Vec::new();
        for (_, entry) in self.surf_slots.drain() {
            reclaim.push(entry.slot);
        }
        if clear_textures {
            for (_, slot) in self.tex_slots.drain() {
                reclaim.push(slot);
            }
        }
        let d = self.dev.device();
        // SAFETY: Device is idle per caller contract.
        unsafe {
            for s in self.snaps.drain(..) {
                reclaim.push(s.slot);
                if s.view != vk::ImageView::null() {
                    d.destroy_image_view(s.view, None);
                }
                if s.image != vk::Image::null() {
                    d.destroy_image(s.image, None);
                }
                if s.mem != vk::DeviceMemory::null() {
                    d.free_memory(s.mem, None);
                }
            }
            for g in self.gcopies.drain(..) {
                reclaim.push(g.slot);
                if g.sview != vk::ImageView::null() && g.sview != g.view {
                    d.destroy_image_view(g.sview, None);
                }
                if g.view != vk::ImageView::null() {
                    d.destroy_image_view(g.view, None);
                }
                if g.image != vk::Image::null() {
                    d.destroy_image(g.image, None);
                }
                if g.mem != vk::DeviceMemory::null() {
                    d.free_memory(g.mem, None);
                }
            }
        }
        for (_, slot) in self.retiring_tex_slots.drain(..) {
            reclaim.push(slot);
        }
        for slot in reclaim {
            self.write_image_slot(
                slot,
                vk::ImageView::null(),
                vk::ImageView::null(),
                vk::ImageView::null(),
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            self.free_tex_slots.push(slot);
        }
        for ff in &mut self.fixed_frames {
            ff.sets.clear();
            ff.cur_pool = 0;
            ff.retire = 0;
            for &pool in &ff.pools {
                // SAFETY: Device is idle per caller contract.
                unsafe {
                    let _ = self
                        .dev
                        .device()
                        .reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty());
                }
            }
        }
        self.fixed_gen = 0;
        self.active_snap = None;
        self.active_zsnap = None;
        self.zsnap_cur = None;
        self.fb_last = FbLast::default();
        self.pipe_cache = [const { None }; 8];
        self.state_lost();
        self.more_reset();
    }

    /// Consumes and returns whether the last draw encountered an unseen
    /// pipeline and requests a command-ring lookahead scan.
    #[inline]
    pub fn take_need_ahead(&mut self) -> bool {
        std::mem::take(&mut self.need_ahead)
    }

    /// Saves live render state and switches to lookahead shadow state.
    pub fn ahead_begin(&mut self, resume: bool) {
        self.ahead_st = self.state;
        self.ahead_st_valid = self.st_valid;
        if resume {
            self.state = self.ahead_fut;
            self.st_valid = self.ahead_fut_valid;
        }
    }

    /// Saves lookahead shadow state for resumption and restores live state.
    pub fn ahead_end(&mut self) {
        self.ahead_fut = self.state;
        self.ahead_fut_valid = self.st_valid;
        self.state = self.ahead_st;
        self.st_valid = self.ahead_st_valid;
    }

    /// Dry-runs a future draw during command-ring lookahead, queuing any
    /// unseen specialized pipeline onto `pipe_async` without recording Vulkan
    /// commands or mutating live draw state.
    pub fn dry_draw(
        &mut self,
        surf_pool: &SurfPool,
        pipe_async: &mut PipeAsync,
        draw: &HleCmdDraw,
        targets: (u32, u32),
    ) -> bool {
        let (rt_id, ds_id) = targets;
        if draw.count == 0 || !self.st_valid {
            return false;
        }
        let rt_surf = surf_pool.get_surf(rt_id);
        let ds_surf = surf_pool.get_surf(ds_id);
        if rt_surf.is_none() && ds_surf.is_none() {
            return false;
        }
        let (rt_fmt, rt_scale) = match rt_surf {
            Some(s) => (s.vk_fmt, s.scale.max(1)),
            None => match ds_surf {
                Some(ds) => (vk::Format::UNDEFINED, ds.scale.max(1)),
                None => (vk::Format::UNDEFINED, 1u32),
            },
        };
        let (ds_fmt, has_stencil, ds_xfmt) = ds_surf
            .map_or((vk::Format::UNDEFINED, false, 0u32), |s| {
                (s.vk_fmt, s.aspect.contains(vk::ImageAspectFlags::STENCIL), s.desc.xfmt)
            });

        let prog = draw.vsh != 0;
        let decl = if draw.nbind != 0 {
            let Ok(d) = self.builder.decl_attrs(draw, prog) else {
                return false;
            };
            d
        } else {
            DeclAttrs::default()
        };
        let mut tex_words = [0u32; 4];
        for s in 0..HLE_TSS_STAGES {
            let tid = draw.tex[s];
            if tid != 0
                && (surf_pool.get_tex(tid).is_some()
                    || Self::tex_surface(surf_pool, tid, rt_id).is_some())
            {
                tex_words[s] = 1;
            }
        }
        let (topology, _) = resolve_topology(draw.prim, self.dev.quirks());
        let dry_zeq = self.zeq_mode(surf_pool, draw, ds_id);
        let built = self.build_draw_state(
            surf_pool,
            draw,
            (rt_id, rt_fmt, rt_scale, ds_id, ds_fmt, has_stencil, ds_xfmt),
            topology,
            &tex_words,
            0,
            (0, [0; 4]),
            dry_zeq,
            (decl.in_mask, decl.int_mask, decl.cmp_mask, decl.w1_mask),
        );
        let lays = built.depth_test && built.depth_write && self.state.rs[RS_ZFUNC] != 0x202;
        let rank = build_rank(draw, lays);
        let vsh_tag = if draw.vsh != 0 { draw.vsh } else { 1 };
        let mut queued_any = false;
        let keys: [Option<&PipeKey>; 2] = [Some(&built.pipe_key), built.pipe_key2.as_deref()];
        for pk in keys.into_iter().flatten() {
            let mut key_buf = [0u8; 704];
            let key_slice = pk.serialize_into(&mut key_buf);
            let key_hash = xxh64(key_slice, 0x5842_504B);
            if self.pipelines.contains_key(&key_hash)
                || self.pending_async.contains_key(&key_hash)
                || self.failed_pipes.contains(&key_hash)
            {
                continue;
            }
            let vsh_tokens = self.flat_vsh_tokens(draw.vsh);
            if pipe_async.queue_ranked(
                PipeJob {
                    hash: key_hash,
                    key_bytes: key_slice.to_vec(),
                    vsh_hash: draw.vsh,
                    vsh_tokens,
                },
                rank,
            ) {
                self.pending_async.insert(key_hash, vsh_tag);
                if pipe_async.mode() == crate::vk::pipeasync::PipeMode::Hybrid {
                    *self.uber_vpend.entry(vsh_tag).or_insert(0) += 1;
                }
                queued_any = true;
            }
        }
        queued_any
    }

    #[expect(clippy::too_many_arguments, reason = "internal pipeline resolver")]
    fn resolve_pipeline(
        &mut self,
        ctx: &mut DrawExecCtx<'_>,
        draw: &HleCmdDraw,
        pipe_key: &PipeKey,
        topo_class: u8,
        decl_ad: &[vk::VertexInputAttributeDescription2EXT<'static>],
        rt_target_redrawn: bool,
        vsh_has_pending: bool,
        rank: u32,
    ) -> Option<(vk::Pipeline, u64, bool)> {
        let prog = draw.vsh != 0;
        let use_psh = self.state.psh != 0;
        let vsh_tag = if draw.vsh != 0 { draw.vsh } else { 1 };
        let mut key_buf = [0u8; 704];
        let key_slice = pipe_key.serialize_into(&mut key_buf);
        let key_hash = xxh64(key_slice, 0x5842_504B);

        let uber_can_cover = self.interpreters_available(ctx.gpl)
            && prog
            && use_psh
            && pipe_key.logic_op == 0
            && topo_class != 3
            && self.builder.uber_vi_ok(draw, decl_ad)
            && self.vsh_progs.get(&pipe_key.vsh_hash).is_some_and(|slots| {
                let opts = self.dev.caps().shader_gen_opts(self.dev.quirks());
                if ffhw_is(slots) {
                    uber_ff_ok(&pipe_key.vsh_key, slots, opts)
                } else {
                    uber_vs_ok(&pipe_key.vsh_key, slots, opts)
                }
            })
            && uber_ps_ok(&pipe_key.psh_key);
        let uber_allowed =
            ctx.pipe_async.mode() == crate::vk::pipeasync::PipeMode::Hybrid && uber_can_cover;

        let mut using_uber = false;
        let pipe = if !vsh_has_pending && let Some(&p) = self.pipelines.get(&key_hash) {
            p
        } else if self.failed_pipes.contains(&key_hash) {
            if uber_can_cover {
                let up = self.get_or_create_uber(ctx, pipe_key, topo_class);
                if up != vk::Pipeline::null() {
                    self.uber_only.insert(key_hash);
                    self.failed_pipes.remove(&key_hash);
                    using_uber = true;
                    up
                } else {
                    return None;
                }
            } else {
                return None;
            }
        } else if let Some(&p) = self.pipelines.get(&key_hash)
            && !(uber_allowed && vsh_has_pending)
        {
            p
        } else if (uber_allowed && vsh_has_pending)
            || (uber_can_cover && self.uber_only.contains(&key_hash))
        {
            let up = self.get_or_create_uber(ctx, pipe_key, topo_class);
            if up != vk::Pipeline::null() {
                using_uber = true;
                up
            } else if let Some(&p) = self.pipelines.get(&key_hash) {
                p
            } else {
                let key_bytes = key_slice.to_vec();
                let vsh_tokens = self.flat_vsh_tokens(draw.vsh);
                let env = PipeBuildEnv {
                    compat: ctx.compat,
                    pcache: ctx.pcache,
                    gpl: Some(ctx.gpl),
                    compiler: ctx.compiler,
                };
                let (res, p) = self.builder.build_specialized(&env, &key_bytes, &vsh_tokens, false);
                if res == PipeBuildResult::Ok && p != vk::Pipeline::null() {
                    self.pipelines.insert(key_hash, p);
                    ctx.pcache.record_recipe(PipelineRecipe {
                        key_hash,
                        key_bytes,
                        vsh_hash: draw.vsh,
                        vsh_tokens,
                    });
                    p
                } else {
                    self.failed_pipes.insert(key_hash);
                    return None;
                }
            }
        } else {
            let key_bytes = key_slice.to_vec();
            let vsh_tokens = self.flat_vsh_tokens(draw.vsh);
            let env = PipeBuildEnv {
                compat: ctx.compat,
                pcache: ctx.pcache,
                gpl: Some(ctx.gpl),
                compiler: ctx.compiler,
            };
            let try_uber_instead =
                |this: &mut Self, ctx: &DrawExecCtx<'_>| -> Option<vk::Pipeline> {
                    if uber_can_cover {
                        let up = this.get_or_create_uber(ctx, pipe_key, topo_class);
                        if up != vk::Pipeline::null() {
                            this.uber_only.insert(key_hash);
                            return Some(up);
                        }
                    }
                    this.failed_pipes.insert(key_hash);
                    None
                };
            match ctx.pipe_async.mode() {
                crate::vk::pipeasync::PipeMode::Sync => {
                    let (res, p) =
                        self.builder.build_specialized(&env, &key_bytes, &vsh_tokens, false);
                    if res == PipeBuildResult::Ok && p != vk::Pipeline::null() {
                        self.pipelines.insert(key_hash, p);
                        ctx.pcache.record_recipe(PipelineRecipe {
                            key_hash,
                            key_bytes,
                            vsh_hash: draw.vsh,
                            vsh_tokens,
                        });
                        p
                    } else {
                        let up = try_uber_instead(self, ctx)?;
                        using_uber = true;
                        up
                    }
                }
                crate::vk::pipeasync::PipeMode::Async => {
                    if rt_target_redrawn && self.pending_async.contains_key(&key_hash) {
                        return None;
                    }
                    let (res, p) =
                        self.builder.build_specialized(&env, &key_bytes, &vsh_tokens, true);
                    if res == PipeBuildResult::Ok && p != vk::Pipeline::null() {
                        self.pipelines.insert(key_hash, p);
                        ctx.pcache.record_recipe(PipelineRecipe {
                            key_hash,
                            key_bytes,
                            vsh_hash: draw.vsh,
                            vsh_tokens,
                        });
                        p
                    } else if res == PipeBuildResult::CompileRequired && rt_target_redrawn {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            self.pending_async.entry(key_hash)
                        {
                            if ctx.pipe_async.queue_ranked(
                                PipeJob {
                                    hash: key_hash,
                                    key_bytes,
                                    vsh_hash: draw.vsh,
                                    vsh_tokens,
                                },
                                rank,
                            ) {
                                e.insert(vsh_tag);
                                self.need_ahead = true;
                                return None;
                            }
                        } else {
                            return None;
                        }
                        let vsh_tokens = self.flat_vsh_tokens(draw.vsh);
                        let key_bytes = key_slice.to_vec();
                        let (res2, p2) =
                            self.builder.build_specialized(&env, &key_bytes, &vsh_tokens, false);
                        if res2 == PipeBuildResult::Ok && p2 != vk::Pipeline::null() {
                            self.pipelines.insert(key_hash, p2);
                            ctx.pcache.record_recipe(PipelineRecipe {
                                key_hash,
                                key_bytes,
                                vsh_hash: draw.vsh,
                                vsh_tokens,
                            });
                            p2
                        } else {
                            let up = try_uber_instead(self, ctx)?;
                            using_uber = true;
                            up
                        }
                    } else {
                        let (res2, p2) =
                            self.builder.build_specialized(&env, &key_bytes, &vsh_tokens, false);
                        if res2 == PipeBuildResult::Ok && p2 != vk::Pipeline::null() {
                            self.pipelines.insert(key_hash, p2);
                            ctx.pcache.record_recipe(PipelineRecipe {
                                key_hash,
                                key_bytes,
                                vsh_hash: draw.vsh,
                                vsh_tokens,
                            });
                            p2
                        } else {
                            let up = try_uber_instead(self, ctx)?;
                            using_uber = true;
                            up
                        }
                    }
                }
                crate::vk::pipeasync::PipeMode::Hybrid => {
                    // Check the driver pipeline cache first only when a warm
                    // disk cache was loaded and this pipeline is not already
                    // queued for async compilation. On a cold cache (or while
                    // already pending), go straight to the uber stand-in to
                    // avoid regenerating GLSL on every draw.
                    let already_pending = self.pending_async.contains_key(&key_hash);
                    let probe_cache =
                        !already_pending && (!uber_allowed || ctx.pcache.has_warm_cache());
                    let (cache_res, cached_p) = if probe_cache {
                        self.builder.build_specialized(&env, &key_bytes, &vsh_tokens, true)
                    } else {
                        (PipeBuildResult::CompileRequired, vk::Pipeline::null())
                    };
                    if cache_res == PipeBuildResult::Ok && cached_p != vk::Pipeline::null() {
                        self.pipelines.insert(key_hash, cached_p);
                        ctx.pcache.record_recipe(PipelineRecipe {
                            key_hash,
                            key_bytes,
                            vsh_hash: draw.vsh,
                            vsh_tokens,
                        });
                        cached_p
                    } else {
                        let up = if uber_allowed {
                            self.get_or_create_uber(ctx, pipe_key, topo_class)
                        } else {
                            vk::Pipeline::null()
                        };
                        if up != vk::Pipeline::null() {
                            if !self.pending_async.contains_key(&key_hash)
                                && ctx.pipe_async.queue_ranked(
                                    PipeJob {
                                        hash: key_hash,
                                        key_bytes: key_bytes.clone(),
                                        vsh_hash: draw.vsh,
                                        vsh_tokens: vsh_tokens.clone(),
                                    },
                                    rank,
                                )
                            {
                                self.pending_async.insert(key_hash, vsh_tag);
                                *self.uber_vpend.entry(vsh_tag).or_insert(0) += 1;
                                self.need_ahead = true;
                            }
                            ctx.pcache.record_recipe(PipelineRecipe {
                                key_hash,
                                key_bytes,
                                vsh_hash: draw.vsh,
                                vsh_tokens,
                            });
                            using_uber = true;
                            up
                        } else {
                            self.need_ahead = true;
                            let (res, p) = self.builder.build_specialized(
                                &env,
                                &key_bytes,
                                &vsh_tokens,
                                false,
                            );
                            if res == PipeBuildResult::Ok && p != vk::Pipeline::null() {
                                self.pipelines.insert(key_hash, p);
                                ctx.pcache.record_recipe(PipelineRecipe {
                                    key_hash,
                                    key_bytes,
                                    vsh_hash: draw.vsh,
                                    vsh_tokens,
                                });
                                p
                            } else {
                                let up2 = try_uber_instead(self, ctx)?;
                                using_uber = true;
                                up2
                            }
                        }
                    }
                }
            }
        };
        Some((pipe, key_hash, using_uber))
    }

    /// Records a draw call into the currently open render pass on `cmd`.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording inside an active render pass on `self.dev`
    /// targeting `(rt_id, ds_id)`.
    pub unsafe fn cmd_draw(
        &mut self,
        ctx: &mut DrawExecCtx<'_>,
        cmd: vk::CommandBuffer,
        draw: &HleCmdDraw,
        targets: (u32, u32),
        vp: &HleCmdViewport,
    ) {
        self.more_valid = false;
        let (rt_id, ds_id) = targets;
        if draw.count == 0 || !self.st_valid {
            return;
        }
        let rt_surf = ctx.surf_pool.get_surf(rt_id);
        let ds_surf = ctx.surf_pool.get_surf(ds_id);
        if rt_surf.is_none() && ds_surf.is_none() {
            return;
        }
        let (rt_fmt, rt_scale, rt_w, rt_h, rt_guest_w, rt_guest_h, rt_target_redrawn) =
            match rt_surf {
                Some(s) => (
                    s.vk_fmt,
                    s.scale.max(1),
                    s.scaled_w.max(1),
                    s.scaled_h.max(1),
                    s.desc.w.max(1),
                    s.desc.h.max(1),
                    s.drawn_prev != 0 && s.drawn_cur != s.drawn_prev,
                ),
                None => match ds_surf {
                    Some(ds) => (
                        vk::Format::UNDEFINED,
                        ds.scale.max(1),
                        ds.scaled_w.max(1),
                        ds.scaled_h.max(1),
                        ds.desc.w.max(1),
                        ds.desc.h.max(1),
                        ds.drawn_prev != 0 && ds.drawn_cur != ds.drawn_prev,
                    ),
                    None => (
                        vk::Format::UNDEFINED,
                        1u32,
                        vp.w.max(1),
                        vp.h.max(1),
                        vp.w.max(1),
                        vp.h.max(1),
                        false,
                    ),
                },
            };
        let (ds_fmt, has_stencil, ds_xfmt) = ds_surf
            .map_or((vk::Format::UNDEFINED, false, 0u32), |s| {
                (s.vk_fmt, s.aspect.contains(vk::ImageAspectFlags::STENCIL), s.desc.xfmt)
            });
        self.drain_async(ctx.pipe_async, ctx.pcache, ctx.swap_count);

        let prog = draw.vsh != 0;
        let decl = if draw.nbind != 0 {
            if let Some((c_prog, c_nbind, c_attr, c_decl)) = self.decl_cache
                && c_prog == prog
                && c_nbind == draw.nbind
                && c_attr == draw.attr
            {
                c_decl
            } else {
                let Ok(d) = self.builder.decl_attrs(draw, prog) else {
                    return;
                };
                self.decl_cache = Some((prog, draw.nbind, draw.attr, d));
                d
            }
        } else {
            DeclAttrs::default()
        };
        let decl_ad = &decl.attrs[..decl.len];
        let (decl_in, decl_ints, decl_cmps, decl_w1s) =
            (decl.in_mask, decl.int_mask, decl.cmp_mask, decl.w1_mask);

        // Resolve per-stage textures, samplers, and stage flags before key build
        // so `pc.tex` slots determine `lin_rect` eligibility (matching reference).
        let use_psh = self.state.psh != 0;
        let vec_mask = if use_psh { Self::vector_stages(&self.state.rs) } else { 0 };
        let mut tex_words = [0u32; 4];
        let mut tex_sig = [0u32; HLE_TSS_STAGES];
        let mut stage_slots = [0u32; 4];
        let mut stage_smps = [self.default_sampler; 4];
        let mut stage_flags = 0u32;
        let mut border_own_mask = 0u8;
        let mut border_cols = [0u32; 4];
        let mut tex_filter_bits = [0u32; 4];
        if use_psh {
            for s in 0..HLE_TSS_STAGES {
                let (slot, smp_idx, smp_handle, lodb, sig, bcol, fbits) = self.resolve_stage(
                    ctx,
                    draw,
                    s,
                    rt_id,
                    false,
                    ((vec_mask >> s) & 1) != 0,
                    &mut stage_flags,
                );
                tex_sig[s] = sig;
                stage_slots[s] = slot;
                stage_smps[s] = smp_handle;
                tex_filter_bits[s] = fbits;
                if let Some(c) = bcol {
                    border_own_mask |= 1u8 << s;
                    border_cols[s] = c;
                }
                tex_words[s] = if self.dev.caps().bindless {
                    slot | (smp_idx << 16) | fbits
                } else {
                    let si = (1 + s as u32) | (((lodb as u32) << LODB_SHIFT) & 0x0FFF);
                    (s as u32) | (si << 16) | fbits
                };
            }
        } else {
            let ff_first =
                if self.state.rs[RS_POINTSPRITEENABLE] != 0 { FF_SPRITE_STAGE } else { 0 };
            for s in ff_first..FF_STAGES {
                if self.state.tss[s][TSS_COLOROP] <= 1 {
                    break;
                }
                let ki = s - ff_first;
                let mut lin = 0u32;
                let (slot, smp_idx, smp_handle, lodb, sig, _, fbits) =
                    self.resolve_stage(ctx, draw, s, rt_id, true, false, &mut lin);
                tex_sig[s] = sig;
                stage_flags |= (((lin >> s) & 1) << ki)
                    | (((lin >> (s + 4)) & 1) << (ki + 4))
                    | (((lin >> (s + 8)) & 1) << (ki + 8));
                stage_slots[ki] = slot;
                stage_smps[ki] = smp_handle;
                tex_filter_bits[ki] = fbits;
                tex_words[ki] = if self.dev.caps().bindless {
                    slot | (smp_idx << 16) | fbits
                } else {
                    let si = (1 + ki as u32) | (((lodb as u32) << LODB_SHIFT) & 0x0FFF);
                    (ki as u32) | (si << 16) | fbits
                };
            }
        }

        let (topology, expand_fan) = resolve_topology(draw.prim, self.dev.quirks());
        let (cap_vk13, cap_eds1, cap_eds2, cap_bindless, cap_push, cap_vids) = {
            let c = self.dev.caps();
            (c.vk13, c.eds1, c.eds2, c.bindless, c.push, c.vids)
        };
        let vsh_tag = if draw.vsh != 0 { draw.vsh } else { 1 };
        let vsh_has_pending =
            !self.uber_vpend.is_empty() && self.uber_vpend.get(&vsh_tag).copied().unwrap_or(0) > 0;

        let mut fast_flags = 0u8;
        if draw.ff_ubo != HLE_DRAW_NO_UBO {
            fast_flags |= 1 << 0;
        }
        if draw.diffuse_cur != 0 {
            fast_flags |= 1 << 1;
        }
        if draw.zconst >= 0.0 {
            fast_flags |= 1 << 2;
        }
        if draw.flat2d != 0 {
            fast_flags |= 1 << 3;
        }
        for (s, &tw) in tex_words.iter().enumerate() {
            if (tw & 0xFFFF) != 0 {
                fast_flags |= 1u8 << (4 + s);
            }
        }
        let has_surf_tex = (tex_sig[0] | tex_sig[1] | tex_sig[2] | tex_sig[3]) & 0x8000_0000 != 0;
        let fast_key = LastPipeKey {
            state_gen: self.state_gen,
            surf_gen: ctx.surf_pool.meta_gen(),
            rt_id,
            ds_id,
            rt_scale,
            active_zeq: self.active_zeq,
            has_snap: self.active_snap.is_some(),
            has_zsnap: self.active_zsnap.is_some(),
            rt_xa: draw.rt_xa != 0,
            vis_open: self.vis_open,
            vsh: draw.vsh,
            prim: draw.prim,
            nbind: draw.nbind,
            imm: draw.imm,
            fvf: draw.fvf,
            stride: draw.stride,
            attr: draw.attr,
            bind_stride: draw.bind_stride,
            tex_sig,
            tex_unset: draw.tex_unset,
            tex_lin: draw.tex_lin,
            tex_ord: draw.tex_ord,
            tex_zcol: draw.tex_zcol,
            tex_edge: draw.tex_edge,
            tex_rect: if has_surf_tex { draw.tex_rect } else { [0; HLE_TSS_STAGES] },
            taps: draw.taps,
            flat2d: draw.flat2d as u8,
            psize: draw.psize.min(0x1FF) as u16,
            one_w: draw.one_w as u8,
            aa_corner: draw.aa_corner as u8,
            flags: fast_flags,
            ff_lights: draw.ff_lights,
            wscale_bits: draw.wscale.to_bits(),
            zscale_bits: draw.zscale.to_bits(),
            zconst_bits: draw.zconst.to_bits(),
            zmin_bits: draw.zmin.to_bits(),
            zmax_bits: draw.zmax.to_bits(),
            border_own_mask,
            border_cols,
            tex_filter_bits,
        };

        let cache_hit = if !vsh_has_pending {
            self.pipe_cache.iter().position(|e| e.as_ref().is_some_and(|c| c.key == fast_key))
        } else {
            None
        };

        let (built, key_hash, mut pipe, mut using_uber, mut pipe2, key_hash2, mut using_uber2) =
            if let Some(hit_idx) = cache_hit {
                if hit_idx > 0 {
                    self.pipe_cache.swap(0, hit_idx);
                }
                let entry = self.pipe_cache[0].as_ref().expect("cache hit");
                (
                    Arc::clone(&entry.built),
                    entry.key_hash,
                    entry.pipe,
                    false,
                    vk::Pipeline::null(),
                    0u64,
                    false,
                )
            } else {
                let built = self.build_draw_state(
                    ctx.surf_pool,
                    draw,
                    (rt_id, rt_fmt, rt_scale, ds_id, ds_fmt, has_stencil, ds_xfmt),
                    topology,
                    &tex_words,
                    stage_flags,
                    (border_own_mask, border_cols),
                    self.active_zeq,
                    (decl_in, decl_ints, decl_cmps, decl_w1s),
                );
                let lays =
                    built.depth_test && built.depth_write && self.state.rs[RS_ZFUNC] != 0x202;
                let rank = build_rank(draw, lays);
                let Some((p1, h1, u1)) = self.resolve_pipeline(
                    ctx,
                    draw,
                    &built.pipe_key,
                    built.topo_class,
                    decl_ad,
                    rt_target_redrawn,
                    vsh_has_pending,
                    rank,
                ) else {
                    return;
                };
                let (p2, h2, u2) = if let Some(k2) = built.pipe_key2.as_deref() {
                    let Some(res2) = self.resolve_pipeline(
                        ctx,
                        draw,
                        k2,
                        built.topo_class,
                        decl_ad,
                        rt_target_redrawn,
                        vsh_has_pending,
                        rank,
                    ) else {
                        return;
                    };
                    res2
                } else {
                    (vk::Pipeline::null(), 0u64, false)
                };
                let built = Arc::new(built);
                if !u1 && !vsh_has_pending && p2 == vk::Pipeline::null() {
                    self.pipe_cache.rotate_right(1);
                    self.pipe_cache[0] = Some(Box::new(LastPipeCache {
                        key: fast_key,
                        built: Arc::clone(&built),
                        key_hash: h1,
                        pipe: p1,
                    }));
                }
                (built, h1, p1, u1, p2, h2, u2)
            };
        if pipe2 != vk::Pipeline::null() && using_uber != using_uber2 {
            // Both passes of a two-pass draw must share the same vertex-input
            // convention (either both specialized or both uber).
            if using_uber {
                let Some(k2) = built.pipe_key2.as_deref() else {
                    return;
                };
                let up2 = self.get_or_create_uber(ctx, k2, built.topo_class);
                if up2 == vk::Pipeline::null() {
                    return;
                }
                pipe2 = up2;
                using_uber2 = true;
            } else {
                let up1 = self.get_or_create_uber(ctx, &built.pipe_key, built.topo_class);
                if up1 == vk::Pipeline::null() {
                    return;
                }
                pipe = up1;
                using_uber = true;
            }
        }
        let pipe_key = &built.pipe_key;

        // Prepare vertex bindings & attributes (plus cur_diffuse / uber_vi dummy).
        let vi = self.prepare_vertex_input(VertexInputReq {
            arena: ctx.arena,
            guest_ram_vk: ctx.guest_ram_vk,
            draw,
            pipe_key,
            decl_ad,
            cur_diffuse: built.cur_diffuse,
            using_uber,
        });
        let vfirst = vi.vfirst;
        let vbind_descs = &vi.vbind_descs[..vi.nbinds];
        let vattr_descs = &vi.vattr_descs[..vi.nattrs];
        let vbufs = &vi.vbufs[..vi.nbinds];
        let voffs = &vi.voffs[..vi.nbinds];
        let vstrides = &vi.vstrides[..vi.nbinds];

        let (pc, min_depth, max_depth) = self.build_push_constants(PushConstInput {
            surf_pool: ctx.surf_pool,
            draw,
            pipe_key,
            tex_words: &tex_words,
            stage_flags,
            rt_geom: (rt_guest_w, rt_guest_h, rt_scale),
            vp,
            built: &built,
            vfirst,
        });
        let pc_bytes = push_constants_bytes(&pc);

        let need_set1 = prog || built.ff_ubo;
        let const_bind = if need_set1 {
            let Some(b) = self.upload_constants(ctx.arena, draw) else {
                return;
            };
            Some(b)
        } else {
            None
        };
        let uber_off = if using_uber {
            let Some(off) = self.upload_uber_cfg(draw, pipe_key, key_hash) else {
                return;
            };
            Some(off)
        } else {
            None
        };
        let uber_off2 = if using_uber2 && pipe2 != vk::Pipeline::null() {
            let Some(k2) = built.pipe_key2.as_deref() else {
                return;
            };
            let Some(off) = self.upload_uber_cfg(draw, k2, key_hash2) else {
                return;
            };
            Some(off)
        } else {
            None
        };
        let push_ssbo_off = if !cap_push {
            let Some(off) = self.alloc_dyn_bytes(&pc_bytes, 256) else {
                return;
            };
            Some(off)
        } else {
            None
        };

        let layout = if using_uber { self.builder.uber_layout } else { self.builder.pipe_layout };
        let set0 = if cap_bindless {
            self.bindless_set
        } else {
            self.alloc_fixed_set(&stage_slots, &stage_smps)
        };
        let d = self.dev.device();
        let quirks = self.dev.quirks();
        // SAFETY: `cmd` is recording inside an active render pass on `self.dev`.
        unsafe {
            // Flush any pending batched strip draw lazily right before the first
            // Vulkan command that changes state or emits a non-batched draw.
            macro_rules! before_cmd {
                () => {
                    if self.batcher.has_pending(cmd) {
                        let _ = self.batcher.flush(&self.dev, cmd);
                    }
                };
            }

            let pipe_new = self.bound_pipe != pipe || self.state_dirty;
            if pipe_new {
                before_cmd!();
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                self.bound_pipe = pipe;
                self.pipes_bound += 1;
                if quirks.contains(GpuQuirks::STATE_AFTER_PIPELINE) {
                    self.state_dirty = true;
                } else if quirks.contains(GpuQuirks::VI_AFTER_PIPELINE) {
                    self.bound_dyn.vi_valid = false;
                }
                if pipe_key.color_fmt == vk::Format::UNDEFINED
                    && quirks.contains(GpuQuirks::BLEND_CONST_RESET)
                {
                    self.bc_lost = true;
                }
            }
            let dirty = self.state_dirty;

            // Full render-target viewport with Y-flip matching shader epilogue.
            let full_vp = vp.w == 0 || vp.h == 0;
            let vp_key = [
                0.0f32.to_bits(),
                (rt_h as f32).to_bits(),
                (rt_w as f32).to_bits(),
                (-(rt_h as f32)).to_bits(),
                min_depth.to_bits(),
                max_depth.to_bits(),
            ];
            if dirty || self.bound_dyn.vp != vp_key {
                before_cmd!();
                d.cmd_set_viewport(
                    cmd,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: rt_h as f32,
                        width: rt_w as f32,
                        height: -(rt_h as f32),
                        min_depth,
                        max_depth,
                    }],
                );
                self.bound_dyn.vp = vp_key;
            }
            let mut sc = if vp.clip != 0 {
                let x1 = vp.cx1.max(0);
                let y1 = vp.cy1.max(0);
                let x2 = vp.cx2.min(rt_guest_w as i32);
                let y2 = vp.cy2.min(rt_guest_h as i32);
                vk::Rect2D {
                    offset: vk::Offset2D {
                        x: x1.saturating_mul(rt_scale as i32),
                        y: y1.saturating_mul(rt_scale as i32),
                    },
                    extent: vk::Extent2D {
                        width: if x2 > x1 {
                            ((x2 - x1) as u32).saturating_mul(rt_scale)
                        } else {
                            0
                        },
                        height: if y2 > y1 {
                            ((y2 - y1) as u32).saturating_mul(rt_scale)
                        } else {
                            0
                        },
                    },
                }
            } else if !full_vp {
                vk::Rect2D {
                    offset: vk::Offset2D {
                        x: (vp.x.saturating_mul(rt_scale)) as i32,
                        y: (vp.y.saturating_mul(rt_scale)) as i32,
                    },
                    extent: vk::Extent2D {
                        width: vp.w.saturating_mul(rt_scale),
                        height: vp.h.saturating_mul(rt_scale),
                    },
                }
            } else {
                vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D { width: rt_w, height: rt_h },
                }
            };
            // Exclusive window clip: split the scissor into rectangles outside
            // the excluded regions and issue the draw once per rectangle.
            let mut xs = [vk::Rect2D::default(); HLE_XCLIP_MAX];
            let mut nx = 0usize;
            if vp.xclip != 0 {
                let r = rt_scale as i32;
                let sc_x2 = sc.offset.x.saturating_add(sc.extent.width as i32);
                let sc_y2 = sc.offset.y.saturating_add(sc.extent.height as i32);
                let count = (vp.xn as usize).min(HLE_XCLIP_MAX);
                for xr in vp.xr.iter().take(count) {
                    let x1 = xr[0].saturating_mul(r).max(sc.offset.x);
                    let y1 = xr[1].saturating_mul(r).max(sc.offset.y);
                    let x2 = xr[2].saturating_mul(r).min(sc_x2);
                    let y2 = xr[3].saturating_mul(r).min(sc_y2);
                    if x2 > x1 && y2 > y1 {
                        xs[nx] = vk::Rect2D {
                            offset: vk::Offset2D { x: x1, y: y1 },
                            extent: vk::Extent2D {
                                width: (x2 - x1) as u32,
                                height: (y2 - y1) as u32,
                            },
                        };
                        nx += 1;
                    }
                }
                sc = if nx > 0 {
                    xs[0]
                } else {
                    vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: 0, height: 0 },
                    }
                };
            }
            let sc_key = (sc.offset.x, sc.offset.y, sc.extent.width, sc.extent.height);
            if dirty || self.bound_dyn.sc != sc_key {
                before_cmd!();
                d.cmd_set_scissor(cmd, 0, &[sc]);
                self.bound_dyn.sc = sc_key;
            }

            // Extended dynamic state 1 (cull, front face, topology, depth/stencil).
            if cap_eds1 {
                let s_ops = [
                    built.stencil_fail,
                    built.stencil_pass,
                    built.stencil_zfail,
                    built.stencil_func,
                ];
                let ds_dirty = dirty || self.depth_dirty;
                let cull_chg = dirty || self.bound_dyn.cull_mode != built.cull_mode;
                let ff_chg = dirty || self.bound_dyn.front_face_ccw != built.front_face_ccw;
                let topo_chg = dirty || self.bound_dyn.topology != topology;
                let dt_chg = ds_dirty || self.bound_dyn.depth_test != built.depth_test;
                let dw_chg = ds_dirty || self.bound_dyn.depth_write != built.depth_write;
                let dop_chg = ds_dirty || self.bound_dyn.depth_op != built.depth_op;
                let st_chg = ds_dirty || self.bound_dyn.stencil_enable != built.stencil_enable;
                let sop_chg = ds_dirty || self.bound_dyn.stencil_ops != s_ops;
                self.depth_dirty = false;
                if cull_chg
                    || ff_chg
                    || topo_chg
                    || dt_chg
                    || dw_chg
                    || dop_chg
                    || st_chg
                    || sop_chg
                {
                    before_cmd!();
                }
                if cap_vk13 {
                    if cull_chg {
                        let cull_flags = match built.cull_mode {
                            1 => vk::CullModeFlags::FRONT,
                            2 => vk::CullModeFlags::BACK,
                            _ => vk::CullModeFlags::NONE,
                        };
                        d.cmd_set_cull_mode(cmd, cull_flags);
                        self.bound_dyn.cull_mode = built.cull_mode;
                    }
                    if ff_chg {
                        let front_face = if built.front_face_ccw {
                            vk::FrontFace::COUNTER_CLOCKWISE
                        } else {
                            vk::FrontFace::CLOCKWISE
                        };
                        d.cmd_set_front_face(cmd, front_face);
                        self.bound_dyn.front_face_ccw = built.front_face_ccw;
                    }
                    if topo_chg {
                        d.cmd_set_primitive_topology(cmd, topology);
                        self.bound_dyn.topology = topology;
                    }
                    if dt_chg {
                        d.cmd_set_depth_test_enable(cmd, built.depth_test);
                        self.bound_dyn.depth_test = built.depth_test;
                    }
                    if dw_chg {
                        d.cmd_set_depth_write_enable(cmd, built.depth_write);
                        self.bound_dyn.depth_write = built.depth_write;
                    }
                    if dop_chg {
                        d.cmd_set_depth_compare_op(
                            cmd,
                            vk::CompareOp::from_raw(i32::from(built.depth_op)),
                        );
                        self.bound_dyn.depth_op = built.depth_op;
                    }
                    if st_chg {
                        d.cmd_set_stencil_test_enable(cmd, built.stencil_enable);
                        self.bound_dyn.stencil_enable = built.stencil_enable;
                    }
                    if sop_chg {
                        d.cmd_set_stencil_op(
                            cmd,
                            vk::StencilFaceFlags::FRONT_AND_BACK,
                            vk::StencilOp::from_raw(i32::from(built.stencil_fail)),
                            vk::StencilOp::from_raw(i32::from(built.stencil_pass)),
                            vk::StencilOp::from_raw(i32::from(built.stencil_zfail)),
                            vk::CompareOp::from_raw(i32::from(built.stencil_func)),
                        );
                        self.bound_dyn.stencil_ops = s_ops;
                    }
                } else if let Some(eds1) = self.dev.ext_extended_dynamic_state() {
                    if cull_chg {
                        let cull_flags = match built.cull_mode {
                            1 => vk::CullModeFlags::FRONT,
                            2 => vk::CullModeFlags::BACK,
                            _ => vk::CullModeFlags::NONE,
                        };
                        eds1.cmd_set_cull_mode(cmd, cull_flags);
                        self.bound_dyn.cull_mode = built.cull_mode;
                    }
                    if ff_chg {
                        let front_face = if built.front_face_ccw {
                            vk::FrontFace::COUNTER_CLOCKWISE
                        } else {
                            vk::FrontFace::CLOCKWISE
                        };
                        eds1.cmd_set_front_face(cmd, front_face);
                        self.bound_dyn.front_face_ccw = built.front_face_ccw;
                    }
                    if topo_chg {
                        eds1.cmd_set_primitive_topology(cmd, topology);
                        self.bound_dyn.topology = topology;
                    }
                    if dt_chg {
                        eds1.cmd_set_depth_test_enable(cmd, built.depth_test);
                        self.bound_dyn.depth_test = built.depth_test;
                    }
                    if dw_chg {
                        eds1.cmd_set_depth_write_enable(cmd, built.depth_write);
                        self.bound_dyn.depth_write = built.depth_write;
                    }
                    if dop_chg {
                        eds1.cmd_set_depth_compare_op(
                            cmd,
                            vk::CompareOp::from_raw(i32::from(built.depth_op)),
                        );
                        self.bound_dyn.depth_op = built.depth_op;
                    }
                    if st_chg {
                        eds1.cmd_set_stencil_test_enable(cmd, built.stencil_enable);
                        self.bound_dyn.stencil_enable = built.stencil_enable;
                    }
                    if sop_chg {
                        eds1.cmd_set_stencil_op(
                            cmd,
                            vk::StencilFaceFlags::FRONT_AND_BACK,
                            vk::StencilOp::from_raw(i32::from(built.stencil_fail)),
                            vk::StencilOp::from_raw(i32::from(built.stencil_pass)),
                            vk::StencilOp::from_raw(i32::from(built.stencil_zfail)),
                            vk::CompareOp::from_raw(i32::from(built.stencil_func)),
                        );
                        self.bound_dyn.stencil_ops = s_ops;
                    }
                }
            }
            if cap_eds2 {
                let bias_en_chg = dirty || self.bound_dyn.raster_bias != built.raster_bias;
                if bias_en_chg || dirty {
                    before_cmd!();
                }
                if cap_vk13 {
                    if bias_en_chg {
                        d.cmd_set_depth_bias_enable(cmd, built.raster_bias);
                        self.bound_dyn.raster_bias = built.raster_bias;
                    }
                    if dirty {
                        d.cmd_set_primitive_restart_enable(cmd, false);
                    }
                } else if let Some(eds2) = self.dev.ext_extended_dynamic_state2() {
                    if bias_en_chg {
                        eds2.cmd_set_depth_bias_enable(cmd, built.raster_bias);
                        self.bound_dyn.raster_bias = built.raster_bias;
                    }
                    if dirty {
                        eds2.cmd_set_primitive_restart_enable(cmd, false);
                    }
                }
            }
            let (bias_const, bias_slope) =
                if built.raster_bias { (built.zofs, built.zslope) } else { (0.0, 0.0) };
            let bias_key = (bias_const.to_bits(), bias_slope.to_bits());
            if dirty || self.bound_dyn.depth_bias != bias_key {
                before_cmd!();
                d.cmd_set_depth_bias(cmd, bias_const, 0.0, bias_slope);
                self.bound_dyn.depth_bias = bias_key;
            }

            let mut bc = unpack_d3d_color(self.state.rs[RS_BLENDCOLOR]);
            if crate::vk::surf::surf_out_bgra(pipe_key.color_fmt) {
                bc.swap(0, 2);
            }
            let bf = built.orig_blend;
            if pipe_key.blend_enable
                && (bf.0 == 0x8003 || bf.0 == 0x8004 || bf.1 == 0x8003 || bf.1 == 0x8004)
                && bf.0 != 0x8001
                && bf.0 != 0x8002
                && bf.1 != 0x8001
                && bf.1 != 0x8002
            {
                bc[0] = bc[3];
                bc[1] = bc[3];
                bc[2] = bc[3];
            }
            let bc_bits = [bc[0].to_bits(), bc[1].to_bits(), bc[2].to_bits(), bc[3].to_bits()];
            if self.bc_lost && pipe_key.color_fmt != vk::Format::UNDEFINED {
                before_cmd!();
                let other = [bc[0], bc[1], bc[2], if bc[3] == 0.0 { 1.0 } else { 0.0 }];
                d.cmd_set_blend_constants(cmd, &other);
                d.cmd_set_blend_constants(cmd, &bc);
                self.bound_dyn.blend_consts = bc_bits;
                self.bc_lost = false;
            } else if dirty || self.bound_dyn.blend_consts != bc_bits {
                before_cmd!();
                d.cmd_set_blend_constants(cmd, &bc);
                self.bound_dyn.blend_consts = bc_bits;
            }
            let scmp = self.state.rs[RS_STENCILMASK] & 0xFF;
            if dirty || self.bound_dyn.stencil_cmp != scmp {
                before_cmd!();
                d.cmd_set_stencil_compare_mask(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, scmp);
                self.bound_dyn.stencil_cmp = scmp;
            }
            let swr = self.state.rs[RS_STENCILWRITEMASK] & 0xFF;
            if dirty || self.bound_dyn.stencil_write != swr {
                before_cmd!();
                d.cmd_set_stencil_write_mask(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, swr);
                self.bound_dyn.stencil_write = swr;
            }
            let sref = self.state.rs[RS_STENCILREF] & 0xFF;
            if dirty || self.bound_dyn.stencil_ref != sref {
                before_cmd!();
                d.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, sref);
                self.bound_dyn.stencil_ref = sref;
            }

            // Bind Set 0 (bindless or fixed-slot) only when layout or set changed.
            if set0 != vk::DescriptorSet::null() && (dirty || self.bound_dyn.set0 != (layout, set0))
            {
                before_cmd!();
                d.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    0,
                    &[set0],
                    &[],
                );
                self.bound_dyn.set0 = (layout, set0);
            }
            // Bind Set 1 (shader constants dynamic UBO) only when shader reads it and changed.
            if let Some((cset, coff)) = const_bind
                && (dirty || self.bound_dyn.set1 != (layout, cset, coff))
            {
                before_cmd!();
                d.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    1,
                    &[cset],
                    &[coff],
                );
                self.bound_dyn.set1 = (layout, cset, coff);
            }
            // Push constants or Set 3 push SSBO (skip when bytes + layout match).
            let pc_chg = dirty
                || !self.bound_dyn.pc_valid
                || self.bound_dyn.pc_layout != layout
                || self.bound_dyn.pc != pc_bytes;
            if pc_chg {
                if cap_push {
                    before_cmd!();
                    d.cmd_push_constants(
                        cmd,
                        layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        &pc_bytes,
                    );
                    self.bound_dyn.pc = pc_bytes;
                    self.bound_dyn.pc_layout = layout;
                    self.bound_dyn.pc_valid = true;
                } else if let Some(off) = push_ssbo_off
                    && self.set3_push_set != vk::DescriptorSet::null()
                {
                    before_cmd!();
                    d.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        layout,
                        3,
                        &[self.set3_push_set],
                        &[off],
                    );
                    self.bound_dyn.pc = pc_bytes;
                    self.bound_dyn.pc_layout = layout;
                    self.bound_dyn.pc_valid = true;
                }
            }
            // Bind UberCfg set when using an uber stand-in.
            if let Some(uoff) = uber_off {
                before_cmd!();
                d.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    self.builder.uber_set_index,
                    &[self.uber_set],
                    &[uoff],
                );
            }

            // Vertex input & vertex buffers (skip when unchanged so consecutive
            // strips stay eligible for primitive-restart batching).
            let vi_chg = dirty || !self.bound_dyn.vi_matches(vbind_descs, vattr_descs);
            let vb_chg = dirty || !self.bound_dyn.vb_matches(vbufs, voffs, vstrides);
            if cap_vids {
                if vi_chg {
                    before_cmd!();
                    if let Some(vids) = self.dev.ext_vertex_input_dynamic_state() {
                        vids.cmd_set_vertex_input(cmd, vbind_descs, vattr_descs);
                    }
                    self.bound_dyn.vi_nbinds = vbind_descs.len();
                    self.bound_dyn.vi_binds[..vbind_descs.len()].copy_from_slice(vbind_descs);
                    self.bound_dyn.vi_nattrs = vattr_descs.len();
                    self.bound_dyn.vi_attrs[..vattr_descs.len()].copy_from_slice(vattr_descs);
                    self.bound_dyn.vi_valid = true;
                }
                if !vbufs.is_empty() && vb_chg {
                    before_cmd!();
                    d.cmd_bind_vertex_buffers(cmd, 0, vbufs, voffs);
                    self.bound_dyn.vb_nbinds = vbufs.len();
                    self.bound_dyn.vb_bufs[..vbufs.len()].copy_from_slice(vbufs);
                    self.bound_dyn.vb_offs[..voffs.len()].copy_from_slice(voffs);
                    self.bound_dyn.vb_strides[..vstrides.len()].copy_from_slice(vstrides);
                    self.bound_dyn.vb_valid = true;
                }
            } else if !vbufs.is_empty() && (vb_chg || vi_chg) {
                before_cmd!();
                if cap_eds1 {
                    if cap_vk13 {
                        d.cmd_bind_vertex_buffers2(cmd, 0, vbufs, voffs, None, Some(vstrides));
                    } else if let Some(eds1) = self.dev.ext_extended_dynamic_state() {
                        eds1.cmd_bind_vertex_buffers2(cmd, 0, vbufs, voffs, None, Some(vstrides));
                    } else {
                        d.cmd_bind_vertex_buffers(cmd, 0, vbufs, voffs);
                    }
                } else {
                    d.cmd_bind_vertex_buffers(cmd, 0, vbufs, voffs);
                }
                self.bound_dyn.vi_nbinds = vbind_descs.len();
                self.bound_dyn.vi_binds[..vbind_descs.len()].copy_from_slice(vbind_descs);
                self.bound_dyn.vi_nattrs = vattr_descs.len();
                self.bound_dyn.vi_attrs[..vattr_descs.len()].copy_from_slice(vattr_descs);
                self.bound_dyn.vi_valid = true;
                self.bound_dyn.vb_nbinds = vbufs.len();
                self.bound_dyn.vb_bufs[..vbufs.len()].copy_from_slice(vbufs);
                self.bound_dyn.vb_offs[..voffs.len()].copy_from_slice(voffs);
                self.bound_dyn.vb_strides[..vstrides.len()].copy_from_slice(vstrides);
                self.bound_dyn.vb_valid = true;
            }
            self.state_dirty = false;

            // Emit draw (indexed, fan-to-list expanded, batched strip, or plain),
            // then replay across any remaining exclusive-clip rectangles and
            // optional second pass for 2-pass signed blend or 16-bit fade.
            let mut replay_indexed: Option<u32> = None;
            let two_pass = pipe2 != vk::Pipeline::null();
            let use_restart = draw.ib_off != u32::MAX && draw.restart != 0 && cap_eds2;
            if draw.ib_off != u32::MAX {
                before_cmd!();
                let ib_bytes = (draw.count as usize).saturating_mul(2);
                if expand_fan {
                    if let Some((buf, off, tri_indices)) =
                        self.stage_expanded_indexed_fan(ctx.arena, draw.ib_off, draw.count)
                    {
                        self.dev.device().cmd_bind_index_buffer(
                            cmd,
                            buf,
                            off,
                            vk::IndexType::UINT16,
                        );
                        self.dev.device().cmd_draw_indexed(
                            cmd,
                            tri_indices,
                            1,
                            0,
                            vfirst as i32,
                            0,
                        );
                        replay_indexed = Some(tri_indices);
                    }
                } else if let Some((buf, off)) =
                    self.stage_arena_range(ctx.arena, draw.ib_off, ib_bytes as u32, 4)
                {
                    if use_restart {
                        if cap_vk13 {
                            self.dev.device().cmd_set_primitive_restart_enable(cmd, true);
                        } else if let Some(eds2) = self.dev.ext_extended_dynamic_state2() {
                            eds2.cmd_set_primitive_restart_enable(cmd, true);
                        }
                    }
                    self.dev.device().cmd_bind_index_buffer(cmd, buf, off, vk::IndexType::UINT16);
                    self.dev.device().cmd_draw_indexed(cmd, draw.count, 1, 0, vfirst as i32, 0);
                    replay_indexed = Some(draw.count);
                }
            } else if expand_fan {
                before_cmd!();
                if let Some((buf, off, tri_indices)) = self.stage_expanded_linear_fan(draw.count) {
                    self.dev.device().cmd_bind_index_buffer(cmd, buf, off, vk::IndexType::UINT32);
                    self.dev.device().cmd_draw_indexed(cmd, tri_indices, 1, 0, vfirst as i32, 0);
                    replay_indexed = Some(tri_indices);
                }
            } else {
                let can_batch = nx <= 1
                    && !two_pass
                    && (!self.batcher.is_sewing() || built.pipe_key.fill_mode == 0);
                if !(can_batch
                    && self.batcher.try_join(&self.dev, cmd, topology, vfirst, draw.count))
                {
                    before_cmd!();
                    self.dev.device().cmd_draw(cmd, draw.count, 1, vfirst, 0);
                }
                if can_batch {
                    self.last_draw = Some(*draw);
                    self.more_valid = true;
                    self.more_vfirst = vfirst;
                    self.more_cb = cmd;
                }
            }
            let draw_valid = replay_indexed.is_some() || (draw.ib_off == u32::MAX && !expand_fan);
            if draw_valid && nx > 1 {
                for &xsc in &xs[1..nx] {
                    self.dev.device().cmd_set_scissor(cmd, 0, &[xsc]);
                    self.bound_dyn.sc =
                        (xsc.offset.x, xsc.offset.y, xsc.extent.width, xsc.extent.height);
                    if let Some(cnt) = replay_indexed {
                        self.dev.device().cmd_draw_indexed(cmd, cnt, 1, 0, vfirst as i32, 0);
                    } else {
                        self.dev.device().cmd_draw(cmd, draw.count, 1, vfirst, 0);
                    }
                }
            }
            if draw_valid && two_pass {
                self.dev.device().cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe2);
                self.bound_pipe = pipe2;
                self.pipes_bound += 1;
                if let Some(uoff2) = uber_off2 {
                    self.dev.device().cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        layout,
                        self.builder.uber_set_index,
                        &[self.uber_set],
                        &[uoff2],
                    );
                }
                if let Some(cnt) = replay_indexed {
                    self.dev.device().cmd_draw_indexed(cmd, cnt, 1, 0, vfirst as i32, 0);
                } else {
                    self.dev.device().cmd_draw(cmd, draw.count, 1, vfirst, 0);
                }
                if nx > 1 {
                    for &xsc in xs[..nx - 1].iter().rev() {
                        self.dev.device().cmd_set_scissor(cmd, 0, &[xsc]);
                        self.bound_dyn.sc =
                            (xsc.offset.x, xsc.offset.y, xsc.extent.width, xsc.extent.height);
                        if let Some(cnt) = replay_indexed {
                            self.dev.device().cmd_draw_indexed(cmd, cnt, 1, 0, vfirst as i32, 0);
                        } else {
                            self.dev.device().cmd_draw(cmd, draw.count, 1, vfirst, 0);
                        }
                    }
                }
            }
            if use_restart && replay_indexed.is_some() {
                if cap_vk13 {
                    self.dev.device().cmd_set_primitive_restart_enable(cmd, false);
                } else if let Some(eds2) = self.dev.ext_extended_dynamic_state2() {
                    eds2.cmd_set_primitive_restart_enable(cmd, false);
                }
            }
            self.verts_drawn += u64::from(draw.count);
        }
    }

    /// Records a [`HleCmdDrawMore`] continuation on the current bound state if
    /// still valid (`true`), or returns `false` when the caller must redraw it
    /// whole (e.g., pass ended or state was lost between draws).
    ///
    /// Returns `true` immediately if the head draw was dropped (`!more_valid`),
    /// so its continuations are dropped with it.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording inside an active render pass on `self.dev`.
    pub unsafe fn try_cmd_draw_more(
        &mut self,
        arena: &ArenaReader,
        _guest_ram_vk: Option<&GuestRamVk>,
        cmd: vk::CommandBuffer,
        more: &HleCmdDrawMore,
    ) -> bool {
        if !self.more_valid {
            return true;
        }
        if more.count == 0 {
            return true;
        }
        let Some(head) = self.last_draw else {
            return true;
        };
        if self.state_dirty || self.more_cb != cmd || self.bound_pipe == vk::Pipeline::null() {
            return false;
        }
        let (topology, expand_fan) = resolve_topology(head.prim, self.dev.quirks());
        let first_i64 = i64::from(self.more_vfirst) + i64::from(more.delta);
        if expand_fan || head.ib_off != u32::MAX || first_i64 < 0 || first_i64 > i64::from(u32::MAX)
        {
            return false;
        }
        if arena.needs_flush() {
            let arena_len = arena.len() as u64;
            if head.nbind > 0 {
                let nb = (head.nbind as usize).min(HLE_DRAW_MAX_BIND);
                for i in 0..nb {
                    if ((head.guest_vb >> i) & 1) == 0 {
                        let st = head.bind_stride[i];
                        let off = u64::from(
                            head.bind_off[i].wrapping_add(st.wrapping_mul(more.delta as u32)),
                        );
                        if off < arena_len {
                            let bytes =
                                u64::from(st).saturating_mul(u64::from(more.count)).max(256);
                            arena.flush(off, (arena_len - off).min(bytes));
                        }
                    }
                }
            } else if (head.guest_vb & HLE_DRAW_GUEST_FVF) == 0 {
                let off = u64::from(
                    head.vb_off.wrapping_add(head.stride.wrapping_mul(more.delta as u32)),
                );
                if off < arena_len {
                    let bytes =
                        u64::from(head.stride).saturating_mul(u64::from(more.count)).max(256);
                    arena.flush(off, (arena_len - off).min(bytes));
                }
            }
        }
        let first = first_i64 as u32;
        // SAFETY: Pipeline, descriptors, push constants, and vertex buffers
        // from `last_draw` remain bound inside the active render pass.
        if unsafe { self.batcher.try_join(&self.dev, cmd, topology, first, more.count) } {
            self.verts_drawn += u64::from(more.count);
            return true;
        }
        // SAFETY: Non-strip continuation on identical bound state.
        unsafe {
            let _ = self.batcher.flush(&self.dev, cmd);
            self.dev.device().cmd_draw(cmd, more.count, 1, first, 0);
        }
        self.verts_drawn += u64::from(more.count);
        true
    }

    /// Copies the currently bound color render target `rt_id` into a cached
    /// sampled snapshot image so a draw can safely read the target it renders
    /// into without a read/write hazard.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording on `self.dev` outside any render pass.
    pub unsafe fn snap_rt(
        &mut self,
        cmd: vk::CommandBuffer,
        compat: &CompatRender,
        surf_pool: &mut SurfPool,
        rt_id: u32,
        draw: &HleCmdDraw,
    ) -> bool {
        let Some((rt_img, w, h, fmt, swz)) = surf_pool
            .get_surf(rt_id)
            .filter(|s| {
                !s.is_depth() && s.image != vk::Image::null() && s.scaled_w > 0 && s.scaled_h > 0
            })
            .map(|s| {
                let mut swz = Self::sample_swz(s);
                for st in 0..HLE_TSS_STAGES {
                    if draw.tex[st] == rt_id {
                        swz = swz.max(Self::stage_swz(draw, st, s));
                    }
                }
                (s.image, s.scaled_w, s.scaled_h, s.vk_fmt, swz)
            })
        else {
            self.active_snap = None;
            return false;
        };

        let idx = if let Some(i) = self
            .snaps
            .iter()
            .position(|e| !e.is_depth && e.w == w && e.h == h && e.fmt == fmt && e.swz == swz)
        {
            i
        } else {
            if self.snaps.len() >= SNAP_MAX {
                self.active_snap = None;
                return false;
            }
            let Some(slot) = self.alloc_tex_slot() else {
                self.active_snap = None;
                return false;
            };
            let Ok((image, mem, view)) = create_snap_image(&self.dev, w, h, fmt, swz, false) else {
                self.free_tex_slots.push(slot);
                self.active_snap = None;
                return false;
            };
            self.write_image_slot(
                slot,
                view,
                vk::ImageView::null(),
                vk::ImageView::null(),
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            self.snaps.push(SnapEntry {
                w,
                h,
                fmt,
                swz,
                is_depth: false,
                image,
                mem,
                view,
                layout: vk::ImageLayout::UNDEFINED,
                slot,
                wgen: 0,
            });
            self.snaps.len() - 1
        };

        let snap_img = self.snaps[idx].image;
        let snap_old = self.snaps[idx].layout;
        let snap_slot = self.snaps[idx].slot;
        let sub = crate::vk::surf::ImageSubRange {
            aspect: vk::ImageAspectFlags::COLOR,
            base_level: 0,
            level_count: 1,
            base_layer: 0,
            layer_count: 1,
        };
        let copy = [vk::ImageCopy {
            src_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            src_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            dst_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            dst_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            extent: vk::Extent3D { width: w, height: h, depth: 1 },
        }];
        // SAFETY: `cmd` is recording outside a render pass and both images belong to `self.dev`.
        unsafe {
            surf_pool.transition_surf(
                &self.dev,
                compat,
                cmd,
                rt_id,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
            crate::vk::surf::cmd_transition_subrange(
                &self.dev,
                compat,
                cmd,
                snap_img,
                snap_old,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                sub,
            );
            self.dev.device().cmd_copy_image(
                cmd,
                rt_img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                snap_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copy,
            );
            crate::vk::surf::cmd_transition_subrange(
                &self.dev,
                compat,
                cmd,
                snap_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                sub,
            );
        }
        self.snaps[idx].layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        self.active_snap = Some((rt_id, snap_slot));
        true
    }

    /// Clears the active self-sampling snapshot override after a draw finishes.
    #[inline]
    pub fn end_snap(&mut self) {
        self.active_snap = None;
    }

    /// Copies the currently bound depth-stencil target `ds_id` into a cached
    /// sampled snapshot image so a draw can sample the depth buffer it is
    /// depth-tested against without a layout/hazard conflict.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording on `self.dev` outside any render pass.
    pub unsafe fn snap_z(
        &mut self,
        cmd: vk::CommandBuffer,
        compat: &CompatRender,
        surf_pool: &mut SurfPool,
        ds_id: u32,
    ) -> bool {
        let Some((ds_img, w, h, fmt, aspect, wgen)) = surf_pool
            .get_surf(ds_id)
            .filter(|s| {
                s.is_depth()
                    && s.image != vk::Image::null()
                    && s.layout != vk::ImageLayout::UNDEFINED
                    && s.scaled_w > 0
                    && s.scaled_h > 0
            })
            .map(|s| (s.image, s.scaled_w, s.scaled_h, s.vk_fmt, s.aspect, s.written_gen))
        else {
            self.active_zsnap = None;
            return false;
        };

        let idx = if let Some(i) = self
            .snaps
            .iter()
            .position(|e| e.is_depth && e.w == w && e.h == h && e.fmt == fmt && e.swz == 0)
        {
            i
        } else {
            if self.snaps.len() >= SNAP_MAX {
                self.active_zsnap = None;
                return false;
            }
            let Some(slot) = self.alloc_tex_slot() else {
                self.active_zsnap = None;
                return false;
            };
            let Ok((image, mem, view)) = create_snap_image(&self.dev, w, h, fmt, 0, true) else {
                self.free_tex_slots.push(slot);
                self.active_zsnap = None;
                return false;
            };
            self.write_image_slot(
                slot,
                view,
                vk::ImageView::null(),
                vk::ImageView::null(),
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            self.snaps.push(SnapEntry {
                w,
                h,
                fmt,
                swz: 0,
                is_depth: true,
                image,
                mem,
                view,
                layout: vk::ImageLayout::UNDEFINED,
                slot,
                wgen: 0,
            });
            self.snaps.len() - 1
        };

        let snap_img = self.snaps[idx].image;
        let snap_old = self.snaps[idx].layout;
        let snap_slot = self.snaps[idx].slot;
        let sub = crate::vk::surf::ImageSubRange {
            aspect,
            base_level: 0,
            level_count: 1,
            base_layer: 0,
            layer_count: 1,
        };
        let copy = [vk::ImageCopy {
            src_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            src_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            dst_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            dst_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            extent: vk::Extent3D { width: w, height: h, depth: 1 },
        }];
        // SAFETY: `cmd` is recording outside a render pass and both images belong to `self.dev`.
        unsafe {
            surf_pool.transition_surf(
                &self.dev,
                compat,
                cmd,
                ds_id,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
            crate::vk::surf::cmd_transition_subrange(
                &self.dev,
                compat,
                cmd,
                snap_img,
                snap_old,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                sub,
            );
            self.dev.device().cmd_copy_image(
                cmd,
                ds_img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                snap_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copy,
            );
            crate::vk::surf::cmd_transition_subrange(
                &self.dev,
                compat,
                cmd,
                snap_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                sub,
            );
        }
        self.snaps[idx].layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        self.snaps[idx].wgen = wgen;
        self.zsnap_cur = Some(idx);
        self.active_zsnap = Some((ds_id, snap_slot));
        true
    }

    /// Clears the active depth self-sampling snapshot override after a draw.
    #[inline]
    pub fn end_zsnap(&mut self) {
        self.active_zsnap = None;
    }

    /// Destroys all Vulkan resources owned by [`DrawEngine`].
    ///
    /// # Safety
    ///
    /// The Vulkan device must be idle with no in-flight GPU work referencing
    /// any resource in this engine.
    pub unsafe fn destroy(&mut self) {
        let d = self.dev.device();
        // SAFETY: Device is idle per caller contract.
        unsafe {
            self.batcher.destroy(&self.dev);
            for (_, p) in self.pipelines.drain() {
                if p != vk::Pipeline::null() {
                    d.destroy_pipeline(p, None);
                }
            }
            for (_, p) in self.uber_pipelines.drain() {
                if p != vk::Pipeline::null() {
                    d.destroy_pipeline(p, None);
                }
            }
            for (_, (_, smp, white, _, _)) in self.samplers.drain() {
                if smp != vk::Sampler::null() {
                    d.destroy_sampler(smp, None);
                }
                if white != vk::Sampler::null() {
                    d.destroy_sampler(white, None);
                }
            }
            for (_, _, smp, white) in self.retiring_smps.drain(..) {
                if smp != vk::Sampler::null() {
                    d.destroy_sampler(smp, None);
                }
                if white != vk::Sampler::null() {
                    d.destroy_sampler(white, None);
                }
            }
            if self.default_sampler != vk::Sampler::null() {
                d.destroy_sampler(self.default_sampler, None);
                self.default_sampler = vk::Sampler::null();
            }
            for (v, img, mem) in [
                (self.white_view_2d, self.white_img, self.white_mem),
                (self.white_view_cube, self.white_cube_img, self.white_cube_mem),
                (self.white_view_3d, self.white_3d_img, self.white_3d_mem),
            ] {
                if v != vk::ImageView::null() {
                    d.destroy_image_view(v, None);
                }
                if img != vk::Image::null() {
                    d.destroy_image(img, None);
                }
                if mem != vk::DeviceMemory::null() {
                    d.free_memory(mem, None);
                }
            }
            for s in self.snaps.drain(..) {
                if s.view != vk::ImageView::null() {
                    d.destroy_image_view(s.view, None);
                }
                if s.image != vk::Image::null() {
                    d.destroy_image(s.image, None);
                }
                if s.mem != vk::DeviceMemory::null() {
                    d.free_memory(s.mem, None);
                }
            }
            for g in self.gcopies.drain(..) {
                if g.sview != vk::ImageView::null() && g.sview != g.view {
                    d.destroy_image_view(g.sview, None);
                }
                if g.view != vk::ImageView::null() {
                    d.destroy_image_view(g.view, None);
                }
                if g.image != vk::Image::null() {
                    d.destroy_image(g.image, None);
                }
                if g.mem != vk::DeviceMemory::null() {
                    d.free_memory(g.mem, None);
                }
            }
            if self.bindless_pool != vk::DescriptorPool::null() {
                d.destroy_descriptor_pool(self.bindless_pool, None);
                self.bindless_pool = vk::DescriptorPool::null();
            }
            for ff in &mut self.fixed_frames {
                ff.sets.clear();
                for pool in ff.pools.drain(..) {
                    if pool != vk::DescriptorPool::null() {
                        d.destroy_descriptor_pool(pool, None);
                    }
                }
            }
            for pool in &mut self.fb_pools {
                if *pool != vk::DescriptorPool::null() {
                    d.destroy_descriptor_pool(*pool, None);
                    *pool = vk::DescriptorPool::null();
                }
            }
            if self.set1_pool != vk::DescriptorPool::null() {
                d.destroy_descriptor_pool(self.set1_pool, None);
                self.set1_pool = vk::DescriptorPool::null();
            }
            self.builder.destroy();
        }
    }

    fn flat_vsh_tokens(&self, vsh_hash: u64) -> Vec<u32> {
        let Some(slots) = self.vsh_progs.get(&vsh_hash) else {
            return Vec::new();
        };
        let mut flat = Vec::with_capacity(slots.len() * 4);
        for s in slots {
            flat.extend_from_slice(s);
        }
        flat
    }

    fn dither_mode(rs: &[u32], rt: Option<&VkSurf>) -> u8 {
        let Some(rt) = rt else {
            return 0;
        };
        if rs[RS_DITHERENABLE] == 0 || !rt.aspect.contains(vk::ImageAspectFlags::COLOR) {
            return 0;
        }
        match rt.vk_fmt {
            vk::Format::R5G6B5_UNORM_PACK16 | vk::Format::B5G6R5_UNORM_PACK16 => 1,
            vk::Format::A1R5G5B5_UNORM_PACK16
            | vk::Format::R5G5B5A1_UNORM_PACK16
            | vk::Format::B5G5R5A1_UNORM_PACK16 => 2,
            _ => 0,
        }
    }

    #[expect(clippy::too_many_arguments, reason = "internal draw-state builder")]
    fn build_draw_state(
        &self,
        surf_pool: &SurfPool,
        draw: &HleCmdDraw,
        rt_ds: (u32, vk::Format, u32, u32, vk::Format, bool, u32),
        topology: vk::PrimitiveTopology,
        tex_words: &[u32; 4],
        stage_flags: u32,
        border_own: (u8, [u32; 4]),
        active_zeq: u8,
        decl: (u32, u16, u16, u16),
    ) -> BuiltDrawState {
        let (rt_id, color_fmt, rt_scale, _ds_id, depth_fmt, has_stencil, ds_xfmt) = rt_ds;
        let (border_own_mask, border_cols) = border_own;
        let (decl_in, decl_ints, decl_cmps, decl_w1s) = decl;
        let rs = &self.state.rs;
        let caps = self.dev.caps();
        let quirks = self.dev.quirks();
        let use_vsh = draw.vsh != 0;
        let use_psh = self.state.psh != 0;
        let flat = u8::from(rs[RS_SHADEMODE] == 0x1D00);
        let has_ds = depth_fmt != vk::Format::UNDEFINED;
        let out_bgra = u8::from(crate::vk::surf::surf_out_bgra(color_fmt));
        let fog_mode =
            if rs[RS_FOGENABLE] != 0 { ((rs[RS_FOGTABLEMODE] & 3) + 1) as u8 } else { 0 };
        let fog_abs = u8::from((rs[RS_FOGTABLEMODE] >> 8) & 1 != 0);
        let alpha_test = u8::from(rs[RS_ALPHATESTENABLE] != 0);
        let alpha_func =
            if rs[RS_ALPHAFUNC] >= 0x200 { ((rs[RS_ALPHAFUNC] - 0x200) & 7) as u8 } else { 7 };
        let spec_on = u8::from(rs[RS_SPECULARENABLE] != 0);

        let mut ff_vs = FfVsKey {
            fvf: if draw.imm != 0 {
                (draw.fvf & (FVF_POSITION_MASK | FVF_NORMAL))
                    | FVF_DIFFUSE
                    | FVF_SPECULAR
                    | (4u32 << FVF_TEXCOUNT_SHIFT)
                    | 0xAA_0000
            } else {
                draw.fvf
            },
            flat,
            cmp_normal: u8::from(!use_vsh && (decl_cmps & 2) != 0),
            ..FfVsKey::default()
        };

        let mut ff_ps = FfPsKey {
            nstages: 0,
            alpha_test,
            alpha_func,
            specular: spec_on,
            flat,
            fog: fog_mode,
            point_sprite: u8::from(draw.prim == 0 && rs[RS_POINTSPRITEENABLE] != 0),
            out_bgra,
            ..FfPsKey::default()
        };
        let ff_first = if rs[RS_POINTSPRITEENABLE] != 0 && !use_psh { FF_SPRITE_STAGE } else { 0 };
        if !use_psh {
            for s in ff_first..FF_STAGES {
                let tss = &self.state.tss[s];
                if tss[TSS_COLOROP] <= 1 {
                    break;
                }
                let ki = s - ff_first;
                ff_ps.nstages = (ki + 1) as u8;
                ff_vs.ntex = (ki + 1) as u8;
                ff_vs.texcoord[ki] = (tss[TSS_TEXCOORDINDEX] & 7) as u8;
                ff_ps.st[ki].colorop = tss[TSS_COLOROP];
                ff_ps.st[ki].colorarg0 = tss[TSS_COLORARG0];
                ff_ps.st[ki].colorarg1 = tss[TSS_COLORARG1];
                ff_ps.st[ki].colorarg2 = tss[TSS_COLORARG2];
                ff_ps.st[ki].alphaop = tss[TSS_ALPHAOP];
                ff_ps.st[ki].alphaarg0 = tss[TSS_ALPHAARG0];
                ff_ps.st[ki].alphaarg1 = tss[TSS_ALPHAARG1];
                ff_ps.st[ki].alphaarg2 = tss[TSS_ALPHAARG2];
                ff_ps.st[ki].resultarg = tss[TSS_RESULTARG];
                ff_ps.st[ki].texture = u8::from(draw.tex[s] != 0);
                ff_ps.st[ki].tex_dim = 2;
                ff_ps.st[ki].unset = ((draw.tex_unset >> s) & 1) as u8;
                ff_ps.st[ki].alpha_kill = u8::from(draw.tex[s] != 0 && tss[TSS_ALPHAKILL] != 0);
            }
        } else {
            ff_ps = FfPsKey::default();
            ff_vs.ntex = FF_STAGES as u8;
            for s in 0..FF_STAGES {
                ff_vs.texcoord[s] = (self.state.tss[s][TSS_TEXCOORDINDEX] & 7) as u8;
            }
        }

        let rhw = (ff_vs.fvf & FVF_POSITION_MASK) == FVF_XYZRHW;
        let mut ff_ubo = false;
        if !use_vsh {
            if rs[RS_FOGENABLE] != 0 {
                ff_vs.fog_src = if (rs[RS_FOGTABLEMODE] & 3) == 0 {
                    FOG_SRC_SPEC_ALPHA
                } else if rs[RS_RANGEFOGENABLE] != 0 {
                    FOG_SRC_RADIAL
                } else {
                    FOG_SRC_PLANAR
                };
            }
            if draw.ff_ubo != HLE_DRAW_NO_UBO {
                if draw.prim == 0 {
                    ff_vs.points = if !rhw && rs[RS_POINTSCALEENABLE] != 0 { 2 } else { 1 };
                }
                if !rhw {
                    let mut tg = false;
                    for st in 0..usize::from(ff_vs.ntex) {
                        if st + ff_first >= FF_STAGES {
                            break;
                        }
                        let tci = (self.state.tss[st + ff_first][TSS_TEXCOORDINDEX] >> 16) as u8;
                        let ttf = self.state.tss[st + ff_first][TSS_TEXTURETRANSFORMFLAGS];
                        ff_vs.texgen[st] = if tci <= TCI_SPHEREMAP { tci } else { 0 };
                        ff_vs.texxform[st] =
                            ((ttf & 7) | if (ttf & 0x100) != 0 { 0x10 } else { 0 }) as u8;
                        tg |= ff_vs.texgen[st] != 0;
                    }
                    if rs[RS_LIGHTING] != 0 && (draw.ff_lights & HLE_DRAW_LIT_DATA) != 0 {
                        ff_vs.lighting = 1;
                        ff_vs.nlights = ((draw.ff_lights & 0xF) as usize).min(FF_LIGHTS) as u8;
                        for i in 0..usize::from(ff_vs.nlights) {
                            ff_vs.light_type[i] = ((draw.ff_lights >> (4 + 2 * i)) & 3) as u8;
                        }
                        ff_vs.specular = spec_on;
                        ff_vs.local_viewer = u8::from(rs[RS_LOCALVIEWER] != 0);
                        ff_vs.colorvertex = u8::from(rs[RS_COLORVERTEX] != 0);
                        ff_vs.src[0] = (rs[RS_DIFFUSEMATERIALSOURCE] & 3) as u8;
                        ff_vs.src[1] = (rs[RS_AMBIENTMATERIALSOURCE] & 3) as u8;
                        ff_vs.src[2] = (rs[RS_SPECULARMATERIALSOURCE] & 3) as u8;
                        ff_vs.src[3] = (rs[RS_EMISSIVEMATERIALSOURCE] & 3) as u8;
                    }
                    let vb = rs[RS_VERTEXBLEND];
                    let pos = ff_vs.fvf & FVF_POSITION_MASK;
                    if (1..=6).contains(&vb) && (0x006..=0x00C).contains(&pos) {
                        ff_vs.blend = (vb.div_ceil(2) + 1) as u8;
                        ff_vs.blend_mix = (vb & 1) as u8;
                    }
                    if ff_vs.lighting != 0 || tg || ff_vs.blend != 0 {
                        ff_vs.normalize = u8::from(rs[RS_NORMALIZENORMALS] != 0);
                    }
                }
                ff_ubo = ff_vs.needs_ubo();
            } else if !rhw && ff_vs.fog_src != FOG_SRC_SPEC_ALPHA {
                ff_vs.fog_src = FOG_SRC_OFF;
            }
        }

        let cur_diffuse = !use_vsh
            && draw.nbind == 0
            && draw.imm == 0
            && draw.diffuse_cur != 0
            && (ff_vs.fvf & FVF_DIFFUSE) == 0
            && ff_vs.lighting == 0;
        if cur_diffuse {
            ff_vs.fvf |= FVF_DIFFUSE;
        }

        // Depth mode, W-buffering, zclamp (disabled under W-buf), and constant depth.
        let wff = !use_vsh && !rhw && draw.wscale > 0.0;
        let wbuf_bool = (use_vsh || rhw || wff)
            && has_ds
            && rs[RS_ZENABLE] == 2
            && !quirks.contains(GpuQuirks::NO_WBUF);
        let wbuf = u8::from(wbuf_bool);
        let zclamp =
            u8::from(has_ds && rs[RS_ZENABLE] != 0 && !wbuf_bool && self.state.zclamp != 0);
        let zcint = draw.zscale == 2.0f32.powi(-24) || draw.zscale == 2.0f32.powi(-16);
        let zconst = use_vsh
            && has_ds
            && rs[RS_ZENABLE] != 0
            && !wbuf_bool
            && draw.zconst >= 0.0
            && (rs[RS_SOLIDOFFSETENABLE] == 0 || zcint);
        let mut zcv = draw.zconst;

        let mut vsh_key = VshKey::default();
        if use_vsh {
            ff_vs = FfVsKey::default();
            let mut in_mask = decl_in;
            for (loc, &packed) in draw.attr.iter().enumerate() {
                if ((decl_in >> loc) & 1) != 0 && (((packed & 0xFF) as u8) >> 4) == 7 {
                    in_mask |= 1u32 << (16 + loc);
                }
            }
            let fog_table = vsh_fog_table(
                rs[RS_FOGENABLE] != 0,
                rs[RS_FOGTABLEMODE],
                f32::from_bits(rs[RS_FOGSTART]),
                f32::from_bits(rs[RS_FOGEND]),
            );
            vsh_key = VshKey {
                in_mask,
                int_mask: decl_ints,
                cmp_mask: decl_cmps,
                flat,
                spec_off: u8::from(self.state.spec == 0),
                wbuf,
                zfree: u8::from(!has_ds || rs[RS_ZENABLE] == 0 || zconst),
                fog_table: u8::from(fog_table),
                zclamp,
                w1_mask: decl_w1s,
            };
        } else {
            ff_vs.wbuf = wbuf;
            ff_vs.zclamp = zclamp;
        }

        let fb_mask = self.fb_stages(surf_pool, draw, rt_id);
        let lop = rs[RS_NV_LOGICOP];
        let mut blend_enable = lop == 0 && rs[RS_ALPHABLENDENABLE] != 0;
        let logic_op: u16 = if lop != 0 && caps.logic_op { lop as u16 } else { 0 };
        let mut src_raw = if lop != 0 { 0 } else { rs[RS_SRCBLEND] };
        let mut dst_raw = if lop != 0 { 0 } else { rs[RS_DESTBLEND] };
        let mut blend_op_raw = if lop != 0 { 0x8006 } else { rs[RS_BLENDOP] };

        let rt_surf = (rt_id != 0).then(|| surf_pool.get_surf(rt_id)).flatten();
        if blend_enable
            && (draw.rt_xa != 0
                || rt_surf.is_some_and(|rt| {
                    matches!(
                        rt.desc.xfmt,
                        crate::tex::XFMT_X8R8G8B8
                            | crate::tex::XFMT_LIN_X8R8G8B8
                            | crate::tex::XFMT_X1R5G5B5
                            | crate::tex::XFMT_LIN_X1R5G5B5
                    )
                }))
        {
            src_raw = blend_factor_forced_alpha(src_raw);
            dst_raw = blend_factor_forced_alpha(dst_raw);
        }

        let orig_blend = (src_raw, dst_raw, blend_op_raw);
        let fade = if blend_enable { self.fade_two_pass(surf_pool, draw, rt_id) } else { 0 };
        let mut two: u8 = 0;
        let mut sblend_eff: u8 = 0;
        if fade != 0 {
            sblend_eff = fade;
            two = fade + 1;
            blend_op_raw = 0x800B;
            src_raw = 1;
        } else if blend_enable
            && (blend_op_raw == 0xF005 || blend_op_raw == 0xF006)
            && self.signed_eq() != 0
            && self.sblend_two_pass(surf_pool, draw, rt_id)
        {
            sblend_eff = if blend_op_raw == 0xF006 { 3 } else { 4 };
            two = if blend_op_raw == 0xF006 { 4 } else { 3 };
            blend_op_raw = 0x8006;
            src_raw = 1;
            dst_raw = 1;
        } else if blend_enable && (blend_op_raw == 0xF005 || blend_op_raw == 0xF006) {
            let sb = self.signed_blend();
            if sb != 0 && rt_surf.is_some_and(|rt| rt.aspect.contains(vk::ImageAspectFlags::COLOR))
            {
                blend_enable = false;
                blend_op_raw = 0x8006;
                sblend_eff = sb;
            } else {
                blend_op_raw = if blend_op_raw == 0xF005 { 0x800B } else { 0x8006 };
            }
        }

        let mut psh_key = PshKey::default();
        let mut lin_rects = [0u32; 4];
        let mut rect_fog_w = 0u32;
        if !use_psh {
            ff_ps.wbuf = wbuf;
            ff_ps.fbfetch = fb_mask & 0x0F;
            ff_ps.sblend = sblend_eff;
        } else {
            let mut ps_regs = [0u32; crate::shader::psh::PS_REGS];
            ps_regs.copy_from_slice(&rs[..crate::shader::psh::PS_REGS]);
            psh_key = PshKey::from_regs(&ps_regs);
            psh_key.set_yuv(rs[RS_NV_YUV]);
            for (s, &col) in border_cols.iter().enumerate() {
                if ((border_own_mask >> s) & 1) != 0 {
                    psh_key.compare |= psh_border_bit(s as u32);
                    psh_key.ckey[s] = col;
                }
            }
            if ((tex_words[0] | tex_words[1] | tex_words[2] | tex_words[3]) & TEX_CONV_MASK) != 0 {
                psh_key.vol |= PSH_CONV;
            }
            psh_key.alpha_test = alpha_test;
            psh_key.alpha_func = alpha_func;
            psh_key.fog = fog_mode;
            psh_key.fog_abs = fog_abs;
            psh_key.wbuf = wbuf;
            psh_key.flat = flat;
            psh_key.out_bgra = out_bgra;
            psh_key.specular = spec_on;
            psh_key.point_sprite = u8::from(draw.prim == 0 && rs[RS_POINTSPRITEENABLE] != 0);
            psh_key.two_side = u8::from(
                rs[RS_TWOSIDEDLIGHTING] != 0
                    && draw.prim >= 3
                    && self.vsh_back.get(&draw.vsh).copied().unwrap_or(false),
            );
            psh_key.fbfetch = fb_mask & 0x0F;
            psh_key.sblend = sblend_eff;

            for s in 0..HLE_TSS_STAGES {
                let tss = &self.state.tss[s];
                let tid = draw.tex[s];
                if tid != 0 && tss[TSS_ALPHAKILL] != 0 {
                    psh_key.alpha_kill |= 1u8 << s;
                }
                let cs = (tss[TSS_COLORSIGN] >> 28) & 0xF;
                if cs != 0 && tid != 0 {
                    if let Some(t) = surf_pool.get_tex(tid) {
                        let (eff, flipped) = stage_color_sign(t.src_xfmt, cs);
                        psh_key.dot_map |= eff << (16 + 4 * s);
                        if flipped {
                            psh_key.input_tex |= 1u32 << s;
                        }
                    } else {
                        psh_key.dot_map |= cs << (16 + 4 * s);
                    }
                }
                let tm_cw = (psh_key.tex_modes >> (5 * s)) & 0x1F;
                if matches!(
                    tm_cw,
                    PST_PROJECT2D | PST_PROJECT3D | PST_BUMPENVMAP | PST_BUMPENVMAP_LUM
                ) {
                    let cw_bits = tss[TSS_NV_CYLWRAP];
                    if (cw_bits & 1) != 0 && tss[TSS_ADDRESSU] == 1 {
                        psh_key.input_tex |= 1u32 << (22 + 2 * s);
                    }
                    if (cw_bits & 2) != 0 && tss[TSS_ADDRESSV] == 1 {
                        psh_key.input_tex |= 1u32 << (23 + 2 * s);
                    }
                }
                if ((psh_key.tsign() >> (4 * s)) & 0xF) != 0 && tss[TSS_MAGFILTER] == 1 {
                    psh_key.dot_map |= 1u32 << (12 + s);
                }
                let mut sfmt = Self::shadow_fmt(surf_pool, tid);
                if sfmt == 0 && tid != 0 && ((draw.tex_zcol >> s) & 1) != 0 {
                    sfmt = 1;
                    psh_key.shadow_col |= 1u8 << s;
                }
                if sfmt != 0 {
                    psh_key.shadow |= 1u8 << s;
                    psh_key.shadow_fmt |= sfmt << (2 * s);
                }
                let ko = tss[TSS_COLORKEYOP] & 3;
                if ko != 0 && tid != 0 {
                    let noalpha = Self::tex_noalpha(surf_pool, tid);
                    psh_key.tex_modes |= psh_ckey_bits(s as u32, ko, noalpha);
                    psh_key.ckey[s] =
                        tss[TSS_COLORKEYCOLOR] & if noalpha { 0x00FF_FFFF } else { 0xFFFF_FFFF };
                }
                if tid != 0 {
                    let tm_s = (psh_key.tex_modes >> (5 * s)) & 0x1F;
                    let tex = surf_pool.get_tex(tid);
                    let sf = if tex.is_none() { surf_pool.get_surf(tid) } else { None };
                    let is_vol = tex.is_some_and(|t| t.is_volume);
                    let is_cube = tex.is_some_and(|t| t.faces == 6)
                        || sf.is_some_and(|sf| sf.desc.faces == 6);
                    let is_flat = !is_vol && !is_cube;
                    if is_vol {
                        psh_key.vol |= 1u8 << s;
                    } else if tm_s == PST_PROJECT3D && is_flat && ((psh_key.shadow >> s) & 1) == 0 {
                        psh_key.tex_modes -= (PST_PROJECT3D - PST_PROJECT2D) << (5 * s);
                    }
                    let tm_eff = (psh_key.tex_modes >> (5 * s)) & 0x1F;
                    let cube_mode = matches!(
                        tm_eff,
                        PST_CUBEMAP
                            | PST_DOT_STR_CUBE
                            | PST_DOT_RFLCT_DIFF
                            | PST_DOT_RFLCT_SPEC
                            | PST_DOT_RFLCT_SPEC_CONST
                    );
                    if ((psh_key.fbfetch >> s) & 1) == 0
                        && ((psh_key.shadow >> s) & 1) == 0
                        && ((is_flat && (cube_mode || tm_eff == PST_DOT_STR_3D))
                            || (is_cube && tm_eff == PST_PROJECT2D))
                    {
                        psh_key.compare |= psh_tkind_bit(s as u32);
                    }
                    let sh = ((psh_key.shadow >> s) & 1) != 0;
                    let samp2d = matches!(tm_eff, PST_DOT_ST | PST_BRDF | PST_DOT_ZW)
                        || (tm_eff == PST_DOT_STR_3D && psh_key.tkind(s as u32))
                        || tm_eff > PST_DOT_RFLCT_SPEC_CONST
                        || (matches!(tm_eff, PST_PROJECT2D | PST_BUMPENVMAP | PST_BUMPENVMAP_LUM)
                            && !is_vol)
                        || (matches!(tm_eff, PST_DPNDNT_AR | PST_DPNDNT_GB) && s == 0);
                    let shadow2d = sh && !is_vol && matches!(tm_eff, PST_PROJECT2D | PST_PROJECT3D);
                    if ((samp2d && !sh) || shadow2d)
                        && ((psh_key.fbfetch >> s) & 1) == 0
                        && (tex_words[s] & 0xFFFF) != 0
                    {
                        let r = self.lin_rect(surf_pool, draw, s);
                        if r != 0 && use_vsh {
                            lin_rects[s] = r;
                            psh_key.vol |= PSH_RECT4;
                        } else if r != 0 && rect_fog_w == 0 {
                            rect_fog_w = r;
                        }
                    }
                }
            }
            if rect_fog_w != 0 {
                psh_key.vol |= PSH_RECT;
            }
            if psh_key.shadow != 0 {
                psh_key.shadow |= ((rs[RS_SHADOWFUNC] & 7) as u8) << 4;
            }
        }

        // Color write mask (computed before 2D blend check).
        let mut cw = nv2a_color_write_mask(rs[RS_COLORWRITEENABLE]);
        if draw.rt_xa != 0 {
            cw &= !8;
        }
        if out_bgra != 0 {
            let r = (cw & 1) != 0;
            let b = (cw & 4) != 0;
            cw = (cw & !5) | u8::from(b) | (u8::from(r) << 2);
        }

        // 16-bit target ordered dithering (none when shader blends or logic op writes).
        if sblend_eff == 0 && lop == 0 {
            psh_key.dither = Self::dither_mode(rs, rt_surf);
        }

        // 2D draw at resolution scale > 1.
        let flat_2d = rt_scale > 1
            && if use_vsh {
                draw.flat2d != 0
            } else {
                rhw || (self.state.mvp[3] == 0.0
                    && self.state.mvp[7] == 0.0
                    && self.state.mvp[11] == 0.0)
            };
        let used_tex = if flat_2d && use_psh { psh_tex_used(&psh_key) } else { 0x0F };
        let mut console_tex = false;
        for s in 0..HLE_TSS_STAGES {
            if ((used_tex >> s) & 1) != 0
                && draw.tex[s] != 0
                && ((draw.tex_unset >> s) & 1) == 0
                && (surf_pool.get_tex(draw.tex[s]).is_some()
                    || ((tex_words[s] & TEX_NEAREST) != 0 && (stage_flags & (16u32 << s)) != 0))
            {
                console_tex = true;
                break;
            }
        }
        let own_read = rt_surf.is_some() && self.active_snap.is_some_and(|(sid, _)| sid == rt_id);
        let two_d = flat_2d
            && ((console_tex
                && (!has_ds || rs[RS_ZENABLE] == 0 || rs[RS_ZFUNC] == 0x207 || draw.flat2d == 1))
                || own_read);
        if use_psh && two_d {
            psh_key.two_d = 1;
            for s in 0..HLE_TSS_STAGES {
                if ((used_tex >> s) & 1) == 0 {
                    psh_key.tex_modes &= !(0x1Fu32 << (5 * s));
                }
            }
            if blend_enable && (cw & 7) != 0 && (fade != 0 || psh_key.sblend == 0) {
                psh_key.two_d |= psh_2d_mix(
                    orig_blend.0,
                    orig_blend.1,
                    if fade != 0 { 0x8006 } else { blend_op_raw },
                );
            }
        } else if !use_psh {
            ff_ps.two_d = u8::from(two_d);
        }

        // D24 quantization cut on devices without native D24S8.
        if !caps.d24s8
            && use_psh
            && has_ds
            && !wbuf_bool
            && rs[RS_ZENABLE] == 1
            && matches!(ds_xfmt, crate::tex::XFMT_D24S8 | crate::tex::XFMT_LIN_D24S8)
        {
            psh_key.vol |= PSH_ZCUT;
        }

        // Polygon offset / depth bias, float depth zmove, constant-depth fold,
        // and redraw tolerance (dropped on zinv GPUs and shadow volume faces).
        let depth_test = has_ds && rs[RS_ZENABLE] != 0;
        let depth_write = depth_test && rs[RS_ZWRITEENABLE] != 0;
        let tri = draw.prim >= 3;
        let mut zslope = f32::from_bits(rs[RS_ZSLOPESCALE]);
        let mut zofs = f32::from_bits(rs[RS_ZOFFSET]);
        let mut bias = depth_test
            && tri
            && rs[RS_SOLIDOFFSETENABLE] != 0
            && zslope.is_finite()
            && zofs.is_finite()
            && (zslope != 0.0 || zofs != 0.0);

        let mut zmove = 0.0f32;
        if !zcint && draw.zscale > 1e-6 && bias && !wbuf_bool {
            zmove = (zofs * draw.zscale).clamp(-1.0, 1.0);
            zofs = 0.0;
            bias = zslope != 0.0;
        }
        if zconst && bias && !(use_psh && (psh_key.vol & PSH_ZCUT) != 0) {
            let st =
                if draw.zscale == 2.0f32.powi(-24) { 1.0 / 16_777_215.0 } else { 1.0 / 65_535.0 };
            zcv = (f64::from(draw.zconst) + f64::from(zofs) * st).clamp(0.0, 1.0) as f32;
            zslope = 0.0;
            zofs = 0.0;
            bias = false;
        }

        let wfloat = wbuf_bool && !zcint;
        let wapart = wbuf_bool && !caps.zinv;
        let f16 = wfloat && matches!(ds_xfmt, crate::tex::XFMT_F16 | crate::tex::XFMT_LIN_F16);
        let zsteps: u32 = if caps.zinv { 0 } else { 1 };
        let zfunc = rs[RS_ZFUNC];
        let redraw = if zfunc == 0x202 {
            wapart || active_zeq != 0
        } else {
            (zfunc == 0x203 || zfunc == 0x206)
                && if wbuf_bool { wapart } else { zsteps != 0 && !Self::volume_faces(rs) }
        };
        let mut eq_band = false;
        let mut zrel = 0.0f32;
        if depth_test && tri && rs[RS_ZWRITEENABLE] == 0 && redraw {
            let d16 = matches!(ds_xfmt, crate::tex::XFMT_D16 | crate::tex::XFMT_LIN_D16);
            let away = if zfunc == 0x206 { 1.0f32 } else { -1.0f32 };
            let steps = if d16 {
                1.0f32
            } else if wbuf_bool {
                2.0f32
            } else if active_zeq != 0 && zfunc == 0x202 {
                1.0f32
            } else {
                zsteps as f32
            };
            eq_band = zfunc == 0x202;
            if !bias {
                zslope = 0.0;
                zofs = 0.0;
            }
            if wfloat {
                zrel = away * if f16 { 2.0f32.powi(-12) } else { 2.0f32.powi(-16) };
            } else {
                zofs += away * steps;
                if wbuf_bool {
                    zrel = away * 2.0f32.powi(-20);
                }
                if wbuf_bool || !eq_band {
                    let sub_bits = self.dev.props().limits.sub_pixel_precision_bits.min(31);
                    let redraw_slope = 2.0f32 / ((1u32 << sub_bits) as f32);
                    zslope += away * redraw_slope / (rt_scale as f32);
                }
            }
            bias = true;
            if eq_band && active_zeq != 0 {
                if use_psh {
                    psh_key.fbfetch |= active_zeq;
                } else {
                    ff_ps.fbfetch |= active_zeq;
                }
            }
        }
        zslope *= rt_scale as f32;
        if wbuf_bool && wff {
            let f = draw.zscale / draw.wscale;
            zofs *= f;
            zslope *= f;
        }
        let shader_bias = wbuf_bool || (use_psh && (psh_key.vol & PSH_ZCUT) != 0);
        let (shader_zofs, shader_zslope, raster_bias) = if shader_bias {
            if bias { (zofs, zslope, false) } else { (0.0, 0.0, false) }
        } else {
            (0.0, 0.0, bias)
        };

        let ff_ccw = rs[RS_FRONTFACE] == 0x0901;
        let cull_mode = if rs[RS_CULLMODE] == 0 {
            0
        } else if rs[RS_CULLMODE] == rs[RS_FRONTFACE] {
            1
        } else {
            2
        };
        let topo_class: u8 = if draw.prim == 0 {
            0
        } else if draw.prim <= 2 {
            1
        } else {
            2
        };
        let fill_mode = if topo_class == 2 && caps.fill_lines {
            let fill_reg = if cull_mode == 1 { rs[RS_NV_BACKMODE] } else { rs[RS_NV_FRONTMODE] };
            match fill_reg {
                0x1B01 => 1,
                0x1B00 => 2,
                _ => 0,
            }
        } else {
            0
        };
        let line_width_8 = if (topo_class == 1 || fill_mode == 1) && caps.wide_lines {
            let lr = self.dev.props().limits.line_width_range;
            let lw = ((rs[RS_NV_LINEWIDTH] & 0x1FF) as f32 / 8.0 * (rt_scale as f32))
                .clamp(lr[0], lr[1]);
            let l8 = (lw * 8.0 + 0.5) as u16;
            if l8 != 8 { l8 } else { 0 }
        } else {
            0
        };
        let psize: u16 = if topo_class == 0 { draw.psize.min(0x1FF) as u16 } else { 0 };

        let depth_op = if eq_band {
            vk::CompareOp::LESS_OR_EQUAL.as_raw() as u8
        } else {
            d3d_compare_op(rs[RS_ZFUNC]).as_raw() as u8
        };
        let stencil_enable = has_stencil && rs[RS_STENCILENABLE] != 0;
        let stencil_func = d3d_compare_op(rs[RS_STENCILFUNC]).as_raw() as u8;
        let stencil_fail = d3d_stencil_op(rs[RS_STENCILFAIL]).as_raw() as u8;
        let stencil_zfail = d3d_stencil_op(rs[RS_STENCILZFAIL]).as_raw() as u8;
        let stencil_pass = d3d_stencil_op(rs[RS_STENCILPASS]).as_raw() as u8;

        // Only bake vertex input / dynamic state into `PipeKey` when the
        // corresponding dynamic state extension is absent.
        let (nbind_k, vattr_k, vstrides_k, fvf_k, fvf_stride_k, imm_k, cur_diffuse_k) = if caps.vids
        {
            (0, [0u32; HLE_DRAW_ATTRS], [0u16; HLE_DRAW_MAX_BIND], 0, 0, false, false)
        } else {
            let nb = (draw.nbind as usize).min(HLE_DRAW_MAX_BIND) as u8;
            let mut vs = [0u16; HLE_DRAW_MAX_BIND];
            if !caps.eds1 {
                for i in 0..usize::from(nb) {
                    vs[i] = draw.bind_stride[i].min(u32::from(u16::MAX)) as u16;
                }
            }
            let fvf_s =
                if !caps.eds1 && nb == 0 { draw.stride.min(u32::from(u16::MAX)) as u16 } else { 0 };
            (
                nb,
                if nb > 0 { draw.attr } else { [0u32; HLE_DRAW_ATTRS] },
                vs,
                if nb == 0 { draw.fvf } else { 0 },
                fvf_s,
                nb == 0 && draw.imm != 0,
                cur_diffuse,
            )
        };

        let key_topo = if caps.eds1 {
            match topo_class {
                0 => vk::PrimitiveTopology::POINT_LIST,
                1 => vk::PrimitiveTopology::LINE_LIST,
                _ => vk::PrimitiveTopology::TRIANGLE_LIST,
            }
        } else {
            topology
        };

        let pipe_key = PipeKey {
            vsh_hash: draw.vsh,
            use_vsh,
            use_psh,
            ff_vs,
            ff_ps,
            vsh_key,
            psh_key,
            color_fmt,
            depth_fmt,
            has_stencil,
            topology: key_topo,
            blend_enable,
            src_blend: d3d_blend_factor(src_raw).as_raw() as u8,
            dst_blend: d3d_blend_factor(dst_raw).as_raw() as u8,
            blend_op: d3d_blend_op(blend_op_raw).as_raw() as u8,
            logic_op,
            color_write_mask: cw,
            cull_mode: if caps.eds1 { 0 } else { cull_mode },
            front_face_ccw: !caps.eds1 && ff_ccw,
            fill_mode,
            line_width_8,
            psize,
            depth_bias_enable: !caps.eds2 && raster_bias,
            depth_test: !caps.eds1 && depth_test,
            depth_write: !caps.eds1 && depth_write,
            depth_op: if caps.eds1 { 0 } else { depth_op },
            stencil_enable: !caps.eds1 && stencil_enable,
            stencil_func: if caps.eds1 { 0 } else { stencil_func },
            stencil_fail: if caps.eds1 { 0 } else { stencil_fail },
            stencil_zfail: if caps.eds1 { 0 } else { stencil_zfail },
            stencil_pass: if caps.eds1 { 0 } else { stencil_pass },
            vattr: vattr_k,
            vstrides: vstrides_k,
            nbind: nbind_k,
            fvf: fvf_k,
            fvf_stride: fvf_stride_k,
            imm: imm_k,
            cur_diffuse: cur_diffuse_k,
        };

        let pipe_key2 = if two != 0 {
            let mut k2 = pipe_key.clone();
            k2.psh_key.sblend = two;
            k2.ff_ps.sblend = two;
            k2.blend_op = d3d_blend_op(0x800B).as_raw() as u8;
            if fade != 0 {
                k2.blend_op = d3d_blend_op(0x8006).as_raw() as u8;
                k2.src_blend = d3d_blend_factor(orig_blend.0).as_raw() as u8;
                k2.dst_blend = d3d_blend_factor(1).as_raw() as u8;
                k2.psh_key.dither = Self::dither_mode(rs, rt_surf);
                if k2.psh_key.dither != 0 {
                    k2.psh_key.sblend = 0;
                    k2.ff_ps.sblend = 0;
                }
            }
            Some(Box::new(k2))
        } else {
            None
        };

        BuiltDrawState {
            pipe_key,
            pipe_key2,
            topo_class,
            rhw,
            ff_ubo,
            cur_diffuse,
            wff,
            wbuf: wbuf_bool,
            wfloat,
            f16,
            zcint,
            zconst,
            zcv,
            zmove,
            zrel,
            two_d,
            orig_blend,
            cull_mode,
            front_face_ccw: ff_ccw,
            depth_test,
            depth_write,
            depth_op,
            stencil_enable,
            stencil_func,
            stencil_fail,
            stencil_zfail,
            stencil_pass,
            raster_bias,
            zofs,
            zslope,
            shader_bias,
            shader_zofs,
            shader_zslope,
            lin_rects,
            rect_fog_w,
        }
    }

    fn get_or_create_uber(
        &mut self,
        ctx: &DrawExecCtx<'_>,
        pipe_key: &PipeKey,
        topo_class: u8,
    ) -> vk::Pipeline {
        let is_ffhw = pipe_key.use_vsh
            && self.vsh_progs.get(&pipe_key.vsh_hash).is_some_and(|slots| ffhw_is(slots));
        let fixed_fn_vs = !pipe_key.use_vsh || is_ffhw;
        let fs_depth = uber_fs_depth(&pipe_key.psh_key);
        let fs_form = if (pipe_key.color_write_mask == 0
            || pipe_key.color_fmt == vk::Format::UNDEFINED)
            && !uber_ps_drops(&pipe_key.psh_key)
        {
            UBER_NONE
        } else {
            uber_fs_form(&pipe_key.psh_key)
        };
        let uk = UberPipeKey {
            fixed_fn_vs,
            fs_depth,
            fs_form,
            color_fmt: pipe_key.color_fmt,
            depth_fmt: pipe_key.depth_fmt,
            has_stencil: pipe_key.has_stencil,
            blend_enable: pipe_key.blend_enable,
            src_blend: pipe_key.src_blend,
            dst_blend: pipe_key.dst_blend,
            blend_op: pipe_key.blend_op,
            color_write_mask: pipe_key.color_write_mask,
            fill_mode: pipe_key.fill_mode,
            line_width_8: pipe_key.line_width_8,
            zclamp: if pipe_key.use_vsh {
                pipe_key.vsh_key.zclamp != 0
            } else {
                pipe_key.ff_vs.zclamp != 0
            },
            topo_class,
        };
        if let Some(&p) = self.uber_pipelines.get(&uk) {
            return p;
        }
        let env = PipeBuildEnv {
            compat: ctx.compat,
            pcache: ctx.pcache,
            gpl: Some(ctx.gpl),
            compiler: ctx.compiler,
        };
        let p = self.builder.build_uber(&env, pipe_key, fixed_fn_vs, fs_depth, fs_form);
        if p != vk::Pipeline::null() {
            self.uber_pipelines.insert(uk, p);
        }
        p
    }

    fn alloc_tex_slot(&mut self) -> Option<u32> {
        if let Some(s) = self.free_tex_slots.pop() {
            return Some(s);
        }
        if self.next_tex_slot < MAX_IMAGES {
            let s = self.next_tex_slot;
            self.next_tex_slot += 1;
            return Some(s);
        }
        // On-demand reap of completed retired texture slots when full.
        if self.last_completed != 0 {
            self.reap_slots(self.last_completed);
            if let Some(s) = self.free_tex_slots.pop() {
                return Some(s);
            }
        }
        None
    }

    fn stage_lod_down(
        &self,
        surf_pool: &SurfPool,
        draw: &HleCmdDraw,
        st: usize,
        rt_id: u32,
    ) -> u16 {
        let Some(ts) = Self::tex_surface(surf_pool, draw.tex[st], rt_id) else {
            return 0;
        };
        if ts.nlevels <= 1 {
            return 0;
        }
        let Some(rt) = surf_pool.get_surf(rt_id) else {
            return 0;
        };
        if ts.scale <= rt.scale {
            return 0;
        }
        ((ts.scale as f32 / rt.scale.max(1) as f32).log2() * 16.0).round().max(0.0) as u16
    }

    fn surf_slot(&mut self, ctx: &mut DrawExecCtx<'_>, tid: u32, req_ord: u32) -> u32 {
        let mut ord = req_ord;
        let mut view = if ord != 0 {
            ctx.surf_pool.order_view(&self.dev, tid, ord, ctx.retire)
        } else {
            vk::ImageView::null()
        };
        let mut cube = vk::ImageView::null();
        let (layout, view_gen) = if view != vk::ImageView::null() {
            let Some(s) = ctx.surf_pool.get_surf(tid) else {
                return 0;
            };
            let lay = if s.general {
                vk::ImageLayout::GENERAL
            } else {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            };
            (lay, s.oview_gen)
        } else {
            ord = 0;
            let need_sample_views = ctx.surf_pool.get_surf(tid).is_some_and(|s| {
                s.general
                    || !s.aspect.contains(vk::ImageAspectFlags::COLOR)
                    || s.vk_fmt == vk::Format::R8_UNORM
                    || s.vk_fmt == vk::Format::R8G8_UNORM
                    || s.is_x_alpha()
            });
            if need_sample_views {
                let (sv, cv) = ctx.surf_pool.sample_views(&self.dev, tid, ctx.retire);
                view = sv;
                cube = cv;
            } else if let Some(s) = ctx.surf_pool.get_surf(tid) {
                view = s.view;
            }
            let Some(s) = ctx.surf_pool.get_surf(tid) else {
                return 0;
            };
            let lay = if s.general {
                vk::ImageLayout::GENERAL
            } else {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            };
            (lay, s.view_gen)
        };
        if view == vk::ImageView::null() {
            return 0;
        }
        let key = (tid, ord);
        if let Some(&existing) = self.surf_slots.get(&key) {
            if existing.view == view && existing.cube == cube && existing.view_gen == view_gen {
                return existing.slot;
            }
            // Allocate a fresh slot so earlier draws referencing the old slot
            // keep reading its descriptor until retirement.
            let slot = if let Some(ns) = self.alloc_tex_slot() {
                self.retiring_tex_slots.push_back((0, existing.slot));
                ns
            } else {
                existing.slot
            };
            self.surf_slots.insert(key, SurfSlotEntry { slot, view, cube, view_gen });
            self.write_image_slot(slot, view, cube, vk::ImageView::null(), layout);
            return slot;
        }
        let Some(slot) = self.alloc_tex_slot() else {
            return 0;
        };
        self.surf_slots.insert(key, SurfSlotEntry { slot, view, cube, view_gen });
        self.write_image_slot(slot, view, cube, vk::ImageView::null(), layout);
        slot
    }

    #[inline]
    #[expect(clippy::too_many_arguments, reason = "internal per-stage texture/sampler resolver")]
    fn resolve_stage(
        &mut self,
        ctx: &mut DrawExecCtx<'_>,
        draw: &HleCmdDraw,
        stage: usize,
        rt_id: u32,
        ff_mode: bool,
        vec_stage: bool,
        flags: &mut u32,
    ) -> (u32, u32, vk::Sampler, i32, u32, Option<u32>, u32) {
        let tid = draw.tex[stage];
        let ord = Self::stage_ord(draw, stage);
        let is_lin = ((draw.tex_lin >> stage) & 1) != 0;
        let mut lod_down = 0u16;
        let sfmt = if tid != 0 && ctx.surf_pool.get_tex(tid).is_none() {
            Self::shadow_fmt(ctx.surf_pool, tid)
        } else {
            0
        };
        let d16 = !ff_mode && sfmt == 2;
        let (slot, tex_sig) = if tid == 0 {
            (0, 0)
        } else if let Some(t) = ctx.surf_pool.get_tex(tid) {
            let lin_tx = crate::tex::fmt_info(t.xfmt).is_some_and(|fi| fi.is_linear());
            if lin_tx {
                *flags |= 1u32 << stage;
            }
            let sig = if tid == rt_id {
                tid | 0x8000_0000
            } else {
                (t.xfmt & 0xFF)
                    | (u32::from(t.is_volume) << 8)
                    | (u32::from(t.faces == 6) << 9)
                    | (1u32 << 10)
                    | ((t.src_xfmt & 0xFF) << 11)
            };
            let sl = if let Some(&existing) = self.tex_slots.get(&tid) {
                existing
            } else {
                let (v2d, vcube, v3d, layout) = if t.is_volume {
                    (vk::ImageView::null(), vk::ImageView::null(), t.view, t.layout)
                } else {
                    (t.view, t.cube_view, vk::ImageView::null(), t.layout)
                };
                if let Some(assigned) = self.alloc_tex_slot() {
                    self.tex_slots.insert(tid, assigned);
                    self.write_image_slot(assigned, v2d, vcube, v3d, layout);
                    assigned
                } else {
                    0
                }
            };
            (sl, sig)
        } else {
            lod_down = self.stage_lod_down(ctx.surf_pool, draw, stage, rt_id);
            let force_white = ff_mode && sfmt != 0;
            let sl = if force_white {
                0
            } else if tid == rt_id
                && Self::tapped(draw, stage)
                && let Some(gidx) = self.gc_cur(ctx.surf_pool, draw, stage, rt_id)
            {
                if is_lin {
                    *flags |= 1u32 << stage;
                }
                self.gcopies[gidx].used = ctx.submit_seq + 1;
                self.gcopies[gidx].slot
            } else if tid == rt_id
                && let Some((snap_rt, snap_slot)) = self.active_snap
                && snap_rt == rt_id
                && let Some(rt) = ctx.surf_pool.get_surf(rt_id)
            {
                if is_lin {
                    *flags |= 1u32 << stage;
                    if rt.scale > 1 {
                        *flags |= 256u32 << stage;
                    }
                }
                if rt.scale > 1 {
                    *flags |= 16u32 << stage;
                }
                snap_slot
            } else if let Some((zsnap_ds, zsnap_slot)) = self.active_zsnap
                && tid == zsnap_ds
                && let Some(ds) = ctx.surf_pool.get_surf(zsnap_ds)
            {
                if is_lin {
                    *flags |= 1u32 << stage;
                    if ds.scale > 1 {
                        *flags |= 256u32 << stage;
                    }
                }
                if ds.scale > 1 {
                    *flags |= 16u32 << stage;
                }
                zsnap_slot
            } else if let Some(ts_scale_and_ok) =
                Self::tex_surface(ctx.surf_pool, tid, rt_id).map(|ts| {
                    (ts.scale, ts.general || ts.layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
            {
                if Self::tapped(draw, stage)
                    && let Some(gidx) = self.gc_cur(ctx.surf_pool, draw, stage, rt_id)
                {
                    if is_lin {
                        *flags |= 1u32 << stage;
                    }
                    self.gcopies[gidx].used = ctx.submit_seq + 1;
                    self.gcopies[gidx].slot
                } else if ts_scale_and_ok.1 {
                    let sl = self.surf_slot(ctx, tid, ord);
                    if is_lin {
                        *flags |= 1u32 << stage;
                        if ts_scale_and_ok.0 > 1 {
                            *flags |= 256u32 << stage;
                        }
                    }
                    if ts_scale_and_ok.0 > 1 {
                        *flags |= 16u32 << stage;
                    }
                    sl
                } else {
                    0
                }
            } else {
                0
            };
            (sl, tid | 0x8000_0000)
        };

        let edge_u = ((draw.tex_edge >> stage) & 1) != 0;
        let edge_v = ((draw.tex_edge >> (4 + stage)) & 1) != 0;
        let mut tss_local = self.state.tss[stage];
        if edge_u {
            tss_local[TSS_ADDRESSU] = 3;
        }
        if edge_v {
            tss_local[TSS_ADDRESSV] = 3;
        }
        let is_depth_stage = sfmt != 0 || ((draw.tex_zcol >> stage) & 1) != 0;
        let mut border_own_col = if ff_mode {
            None
        } else {
            self.border_own(ctx.surf_pool, &tss_local, tid, is_depth_stage)
        };
        let mut bc_override_kind = 0u64;
        if let Some(col) = border_own_col
            && (col == 0xFF00_0000 || col == 0xFFFF_FFFF)
        {
            tss_local[TSS_BORDERCOLOR] = col;
            bc_override_kind = if col == 0xFF00_0000 { 1 } else { 2 };
            border_own_col = None;
        }
        let border_two = border_own_col.is_some();
        let filter_bits = Self::tex_nearest(&self.state.tss[stage])
            | if (draw.taps & hle_draw_soft(stage)) != 0 { 2u32 << TEX_CONV_SHIFT } else { 0 };

        let cache_key = u64::from(lod_down)
            | (u64::from(d16) << 16)
            | (u64::from(vec_stage) << 17)
            | (u64::from(border_two) << 18)
            | (u64::from(edge_u) << 19)
            | (u64::from(edge_v) << 20)
            | (bc_override_kind << 21);
        let cached = self.stage_smp_cache[stage];
        if cached.0 == self.state_gen && cached.1 == cache_key {
            return (slot, cached.2, cached.3, cached.4, tex_sig, border_own_col, filter_bits);
        }

        let min_filter = (tss_local[TSS_MINFILTER] & 7) as u8;
        let sk = SamplerKey {
            mag_filter: (tss_local[TSS_MAGFILTER] & 7) as u8,
            min_filter,
            mip_filter: (tss_local[TSS_MIPFILTER] & 7) as u8,
            addr_u: (tss_local[TSS_ADDRESSU] & 7) as u8,
            addr_v: (tss_local[TSS_ADDRESSV] & 7) as u8,
            addr_w: (tss_local[TSS_ADDRESSW] & 7) as u8,
            max_mip_level: tss_local[TSS_MAXMIPLEVEL].min(15) as u8,
            border_color: tss_local[TSS_BORDERCOLOR],
            lod_bias_bits: tss_local[TSS_MIPMAPLODBIAS],
            lod_down,
            d16,
            own_aniso: if min_filter == 3 {
                tss_local[TSS_MAXANISOTROPY].min(255) as u8
            } else {
                0
            },
            forced_aniso: if vec_stage { 0 } else { self.anisotropy },
            border_two,
        };
        let (smp_idx, smp_handle, lodb) = self.get_or_create_sampler(sk);
        self.stage_smp_cache[stage] = (self.state_gen, cache_key, smp_idx, smp_handle, lodb);
        (slot, smp_idx, smp_handle, lodb, tex_sig, border_own_col, filter_bits)
    }

    fn get_or_create_sampler(&mut self, key: SamplerKey) -> (u32, vk::Sampler, i32) {
        self.smp_clock = self.smp_clock.wrapping_add(1);
        let cur = self.smp_clock;
        if let Some(entry) = self.samplers.get_mut(&key) {
            entry.4 = cur;
            return (entry.0, entry.1, entry.3);
        }
        if self.next_sampler_slot >= MAX_SAMPLERS && self.free_smp_slots.is_empty() {
            // Table is full: retire the least-recently-used sampler (its slot
            // returns to `free_smp_slots` once the GPU finishes with it) and
            // fall back to the nearest live sampler for this draw.
            if let Some((&evict_key, _)) = self
                .samplers
                .iter()
                .filter(|&(_, &(slot, _, _, _, used))| slot != 0 && used < cur)
                .min_by_key(|&(_, &(_, _, _, _, used))| used)
                && let Some((slot, old_smp, old_white, _, _)) = self.samplers.remove(&evict_key)
            {
                self.retiring_smps.push_back((0, slot, old_smp, old_white));
            }
            return self.nearest_sampler(key, cur);
        }
        let caps = self.dev.caps();
        let lin_mag = key.mag_filter >= 2;
        let lin_min = key.min_filter >= 2;
        let mip = key.mip_filter;

        let bc = key.border_color;
        let bc_rgba = if key.d16 {
            let dv = f32::from((bc & 0xFFFF) as u16) / 65535.0;
            [dv, dv, dv, dv]
        } else {
            [
                ((bc >> 16) & 0xFF) as f32 / 255.0,
                ((bc >> 8) & 0xFF) as f32 / 255.0,
                (bc & 0xFF) as f32 / 255.0,
                ((bc >> 24) & 0xFF) as f32 / 255.0,
            ]
        };
        let mut cbc = vk::SamplerCustomBorderColorCreateInfoEXT::default()
            .custom_border_color(vk::ClearColorValue { float32: bc_rgba })
            .format(vk::Format::UNDEFINED);
        let border = if caps.cbc_any {
            vk::BorderColor::FLOAT_CUSTOM_EXT
        } else if key.d16 {
            if bc_rgba[0] < 0.5 {
                vk::BorderColor::FLOAT_OPAQUE_BLACK
            } else {
                vk::BorderColor::FLOAT_OPAQUE_WHITE
            }
        } else if bc_rgba[3] < 0.5 || key.border_two {
            vk::BorderColor::FLOAT_TRANSPARENT_BLACK
        } else if bc_rgba[0] + bc_rgba[1] + bc_rgba[2] < 1.5 {
            vk::BorderColor::FLOAT_OPAQUE_BLACK
        } else {
            vk::BorderColor::FLOAT_OPAQUE_WHITE
        };

        let aniso = if lin_min && mip != 0 && caps.aniso && caps.max_aniso >= 2.0 {
            f32::from(key.own_aniso).max(f32::from(key.forced_aniso)).min(caps.max_aniso)
        } else {
            0.0
        };
        let aniso_en = aniso >= 2.0;

        let raw_bias = f32::from_bits(key.lod_bias_bits);
        let mut bias = if raw_bias.is_finite() { raw_bias.clamp(-15.0, 15.0) } else { 0.0 };
        bias -= f32::from(key.lod_down) / 16.0;
        let lim = caps.max_lod_bias;
        bias = bias.clamp(-lim, lim);
        let mut lodb = 0i32;
        if !caps.lod_bias {
            lodb = (bias * 16.0).round().clamp(-LODB_MAX as f32, LODB_MAX as f32) as i32;
            bias = 0.0;
        }

        let min_lod = f32::from(key.max_mip_level);
        let max_lod = if mip != 0 { vk::LOD_CLAMP_NONE } else { min_lod + 0.25 };
        let mut sci = vk::SamplerCreateInfo::default()
            .mag_filter(if lin_mag { vk::Filter::LINEAR } else { vk::Filter::NEAREST })
            .min_filter(if lin_min { vk::Filter::LINEAR } else { vk::Filter::NEAREST })
            .mipmap_mode(if mip >= 2 {
                vk::SamplerMipmapMode::LINEAR
            } else {
                vk::SamplerMipmapMode::NEAREST
            })
            .address_mode_u(d3d_address_mode(key.addr_u))
            .address_mode_v(d3d_address_mode(key.addr_v))
            .address_mode_w(d3d_address_mode(key.addr_w))
            .mip_lod_bias(bias)
            .anisotropy_enable(aniso_en)
            .max_anisotropy(if aniso_en { aniso } else { 1.0 })
            .min_lod(min_lod)
            .max_lod(max_lod)
            .border_color(border);
        if caps.cbc_any {
            sci = sci.push_next(&mut cbc);
        }
        // SAFETY: Valid sampler create info on `self.dev`.
        let Ok(smp) = (unsafe { self.dev.device().create_sampler(&sci, None) }) else {
            return (0, self.default_sampler, 0);
        };
        let white = if key.border_two {
            let sci_white = sci.border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE);
            // SAFETY: Valid sampler create info on `self.dev`.
            unsafe { self.dev.device().create_sampler(&sci_white, None) }
                .unwrap_or(vk::Sampler::null())
        } else {
            vk::Sampler::null()
        };
        let idx = if let Some(recycled) = self.free_smp_slots.pop() {
            recycled
        } else {
            let slot = self.next_sampler_slot;
            self.next_sampler_slot += 1;
            slot
        };
        self.samplers.insert(key, (idx, smp, white, lodb, cur));
        self.write_sampler_slot(idx, smp, white);
        (idx, smp, lodb)
    }

    fn nearest_sampler(&mut self, key: SamplerKey, cur: u64) -> (u32, vk::Sampler, i32) {
        let best_key = self.samplers.keys().copied().max_by_key(|k| {
            let mut score = 0u32;
            if k.addr_u == key.addr_u && k.addr_v == key.addr_v && k.addr_w == key.addr_w {
                score += 16;
            }
            if (k.mag_filter >= 2) == (key.mag_filter >= 2) {
                score += 4;
            }
            if (k.min_filter >= 2) == (key.min_filter >= 2) {
                score += 4;
            }
            if k.mip_filter == key.mip_filter {
                score += 2;
            }
            if k.border_color == key.border_color {
                score += 1;
            }
            score
        });
        if let Some(bk) = best_key
            && let Some(entry) = self.samplers.get_mut(&bk)
        {
            entry.4 = cur;
            return (entry.0, entry.1, entry.3);
        }
        (0, self.default_sampler, 0)
    }

    fn write_image_slot(
        &mut self,
        slot: u32,
        v2d: vk::ImageView,
        vcube: vk::ImageView,
        v3d: vk::ImageView,
        layout: vk::ImageLayout,
    ) {
        let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let i0 = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: if v2d != vk::ImageView::null() { v2d } else { self.white_view_2d },
            image_layout: if v2d != vk::ImageView::null() { layout } else { ro },
        };
        let i1 = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: if vcube != vk::ImageView::null() { vcube } else { self.white_view_cube },
            image_layout: if vcube != vk::ImageView::null() { layout } else { ro },
        };
        let i2 = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: if v3d != vk::ImageView::null() { v3d } else { self.white_view_3d },
            image_layout: if v3d != vk::ImageView::null() { layout } else { ro },
        };

        if (slot as usize) < self.mirror.len() {
            self.mirror[slot as usize] = MirrorSlot {
                views: [i0.image_view, i1.image_view, i2.image_view],
                layouts: [i0.image_layout, i1.image_layout, i2.image_layout],
            };
            self.next_mirror_id = self.next_mirror_id.wrapping_add(1);
            self.mirror_id[slot as usize] = self.next_mirror_id;
        }
        if !self.dev.caps().bindless || self.bindless_set == vk::DescriptorSet::null() {
            return;
        }
        let s0 = [i0];
        let s2 = [i1];
        let s3 = [i2];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.bindless_set)
                .dst_binding(0)
                .dst_array_element(slot)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&s0),
            vk::WriteDescriptorSet::default()
                .dst_set(self.bindless_set)
                .dst_binding(2)
                .dst_array_element(slot)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&s2),
            vk::WriteDescriptorSet::default()
                .dst_set(self.bindless_set)
                .dst_binding(3)
                .dst_array_element(slot)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&s3),
        ];
        // SAFETY: `self.bindless_set` has `UPDATE_AFTER_BIND` and valid views.
        unsafe {
            self.dev.device().update_descriptor_sets(&writes, &[]);
        }
    }

    fn write_sampler_slot(&self, slot: u32, smp: vk::Sampler, white: vk::Sampler) {
        if !self.dev.caps().bindless || self.bindless_set == vk::DescriptorSet::null() {
            return;
        }
        let white_s = if white != vk::Sampler::null() { white } else { smp };
        let i0 = [vk::DescriptorImageInfo {
            sampler: smp,
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        }];
        let i1 = [vk::DescriptorImageInfo {
            sampler: white_s,
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        }];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.bindless_set)
                .dst_binding(1)
                .dst_array_element(slot)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&i0),
            vk::WriteDescriptorSet::default()
                .dst_set(self.bindless_set)
                .dst_binding(1)
                .dst_array_element(MAX_SAMPLERS + slot)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&i1),
        ];
        let count = if self.dev.caps().border_two { 2 } else { 1 };
        // SAFETY: `self.bindless_set` is valid and `smp`/`white_s` are live.
        unsafe {
            self.dev.device().update_descriptor_sets(&writes[..count], &[]);
        }
    }

    /// Retires the current full non-bindless descriptor-set generation and
    /// switches to a free generation, returning `false` while every other
    /// generation is still awaiting GPU completion.
    fn fx_next_gen(&mut self) -> bool {
        for i in 0..self.fixed_frames.len() {
            if i != self.fixed_gen
                && self.fixed_frames[i].retire == 0
                && self.fixed_frames[i].sets.is_empty()
            {
                self.fixed_frames[self.fixed_gen].retire = FRAMES_IN_FLIGHT as u32;
                self.fixed_gen = i;
                return true;
            }
        }
        false
    }

    fn alloc_fixed_set(
        &mut self,
        stage_slots: &[u32; 4],
        stage_smps: &[vk::Sampler; 4],
    ) -> vk::DescriptorSet {
        let mut imgs = [self.mirror[0]; 4];
        let mut ids = [0u64; 4];
        let max_idx = self.mirror.len() - 1;
        for s in 0..4 {
            let slot = (stage_slots[s] as usize).min(max_idx);
            imgs[s] = self.mirror[slot];
            ids[s] = self.mirror_id[slot];
        }
        let key = FixedKey { ids, smps: *stage_smps };
        if let Some(&set) = self.fixed_frames[self.fixed_gen].sets.get(&key) {
            return set;
        }
        let layouts = [self.builder.set0_layout];
        let set = loop {
            let ff = &mut self.fixed_frames[self.fixed_gen];
            if ff.cur_pool == ff.pools.len() {
                let sizes = [
                    vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::SAMPLED_IMAGE,
                        descriptor_count: 3 * FIXED_TEX_SLOTS * FIXED_SETS_PER_POOL,
                    },
                    vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::SAMPLER,
                        descriptor_count: FIXED_SMP_SLOTS * FIXED_SETS_PER_POOL,
                    },
                ];
                let pci = vk::DescriptorPoolCreateInfo::default()
                    .max_sets(FIXED_SETS_PER_POOL)
                    .pool_sizes(&sizes);
                let created = if ff.pools.len() < FIXED_MAX_POOLS {
                    // SAFETY: Valid pool create info on `self.dev`.
                    unsafe { self.dev.device().create_descriptor_pool(&pci, None) }.ok()
                } else {
                    None
                };
                if let Some(pool) = created {
                    ff.pools.push(pool);
                } else {
                    let had_pools = !ff.pools.is_empty();
                    if !had_pools || !self.fx_next_gen() {
                        return vk::DescriptorSet::null();
                    }
                    continue;
                }
            }
            let pool =
                self.fixed_frames[self.fixed_gen].pools[self.fixed_frames[self.fixed_gen].cur_pool];
            let ai = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts);
            // SAFETY: Valid pool and layout on `self.dev`.
            match unsafe { self.dev.device().allocate_descriptor_sets(&ai) } {
                Ok(mut v) => break v.pop().unwrap_or(vk::DescriptorSet::null()),
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) => {
                    self.fixed_frames[self.fixed_gen].cur_pool += 1;
                }
                Err(_) => return vk::DescriptorSet::null(),
            }
        };
        if set == vk::DescriptorSet::null() {
            return set;
        }
        let d = self.dev.device();

        let mut i2d = [vk::DescriptorImageInfo::default(); 4];
        let mut icube = [vk::DescriptorImageInfo::default(); 4];
        let mut i3d = [vk::DescriptorImageInfo::default(); 4];
        for s in 0..4 {
            let m = imgs[s];
            i2d[s] = vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: m.views[0],
                image_layout: m.layouts[0],
            };
            icube[s] = vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: m.views[1],
                image_layout: m.layouts[1],
            };
            i3d[s] = vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: m.views[2],
                image_layout: m.layouts[2],
            };
        }
        let mut ismp = [vk::DescriptorImageInfo::default(); 5];
        ismp[0].sampler = self.default_sampler;
        for s in 0..4 {
            ismp[1 + s].sampler = stage_smps[s];
        }

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&i2d),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&ismp),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&icube),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&i3d),
        ];
        // SAFETY: `set` belongs to the active generation and views are live.
        unsafe {
            d.update_descriptor_sets(&writes, &[]);
        }
        self.fixed_frames[self.fixed_gen].sets.insert(key, set);
        set
    }

    fn lin_rect(&self, surf_pool: &SurfPool, draw: &HleCmdDraw, st: usize) -> u32 {
        let tid = draw.tex[st];
        if ((draw.tex_lin >> st) & 1) == 0 || tid == 0 || surf_pool.get_tex(tid).is_some() {
            return 0;
        }
        let Some(sf) = surf_pool.get_surf(tid) else {
            return 0;
        };
        let r = draw.tex_rect[st];
        let mut w = (r >> 16) & 0x1FFF;
        let mut h = r & 0x1FFF;
        if w == 0
            || h == 0
            || sf.desc.w == 0
            || sf.desc.h == 0
            || (w >= sf.desc.w && h >= sf.desc.h)
        {
            return 0;
        }
        w = w.min(sf.desc.w);
        h = h.min(sf.desc.h);
        if w > 4096 || h > 4096 {
            return 0;
        }
        const CLASS: [u32; 8] = [2, 2, 3, 0, 1, 0, 2, 2];
        let t = &self.state.tss[st];
        let au = CLASS[(t[TSS_ADDRESSU] & 7) as usize];
        let av = CLASS[(t[TSS_ADDRESSV] & 7) as usize];
        (w - 1)
            | ((h - 1) << 12)
            | (au << 24)
            | (av << 26)
            | (((st as u32) & 1) << 28)
            | (1u32 << 29)
            | (((st as u32) >> 1) << 31)
    }

    fn build_push_constants(&self, input: PushConstInput<'_>) -> (PushConstants, f32, f32) {
        let PushConstInput {
            surf_pool,
            draw,
            pipe_key,
            tex_words,
            stage_flags,
            rt_geom: (guest_w_u, guest_h_u, rt_scale),
            vp,
            built,
            vfirst,
        } = input;
        let rs = &self.state.rs;
        let xs = self.state.xs.max(1) as f32;
        let ys = self.state.ys.max(1) as f32;
        let aa_x = if self.state.aa != 0 { xs } else { 1.0 };
        let aa_y = if self.state.aa != 0 { ys } else { 1.0 };
        let guest_w = guest_w_u.max(1) as f32;
        let guest_h = guest_h_u.max(1) as f32;

        let by_2d = built.two_d;
        let corner = draw.aa_corner != 0
            && self.state.aa != 0
            && !by_2d
            && draw.prim > vk::PrimitiveTopology::LINE_STRIP.as_raw() as u32;
        let keep_place = ((aa_x > 1.0 || aa_y > 1.0) && !corner)
            || (by_2d && draw.prim <= vk::PrimitiveTopology::LINE_STRIP.as_raw() as u32);
        let flags = stage_flags
            | (rt_scale.min(255) << 16)
            | (surf_pool.rscale().min(255) << 24)
            | if keep_place { TEXEL_EDGE_FLAG } else { 0 }
            | if by_2d { FLAT2D_FLAG } else { 0 }
            | if aa_x > 1.0 { AA_X2_FLAG } else { 0 }
            | if aa_y > 1.0 { AA_Y2_FLAG } else { 0 };

        let mut psc = [0u32; 20];
        if self.state.psh != 0 {
            psc[..8].copy_from_slice(&rs[PS_C0..PS_C0 + 8]);
            psc[8..16].copy_from_slice(&rs[PS_C1..PS_C1 + 8]);
            psc[16] = rs[PS_FINAL_C0];
            psc[17] = rs[PS_FINAL_C1];
        }
        if built.shader_bias {
            psc[18] = built.shader_zofs.to_bits();
            psc[19] = built.shader_zslope.to_bits();
        }

        let mut bump = [0u32; 4];
        let mut bump3 = [0u32; 2];
        let mut bumpl = [0u32; 3];
        if self.state.psh != 0 {
            for st in 1..4 {
                let m = (pipe_key.psh_key.tex_modes >> (5 * st)) & 0x1F;
                if m == PST_BUMPENVMAP || m == PST_BUMPENVMAP_LUM {
                    let t = &self.state.tss[st];
                    let w0 = pack_half2(
                        f32::from_bits(t[TSS_BUMPENVMAT00]),
                        f32::from_bits(t[TSS_BUMPENVMAT00 + 1]),
                    );
                    let w1 = pack_half2(
                        f32::from_bits(t[TSS_BUMPENVMAT00 + 2]),
                        f32::from_bits(t[TSS_BUMPENVMAT00 + 3]),
                    );
                    if st == 3 {
                        bump3 = [w0, w1];
                    } else {
                        bump[2 * (st - 1)] = w0;
                        bump[2 * (st - 1) + 1] = w1;
                    }
                    bumpl[st - 1] = pack_half2(
                        f32::from_bits(t[TSS_BUMPENVMAT00 + 4]),
                        f32::from_bits(t[TSS_BUMPENVMAT00 + 5]),
                    );
                }
            }
        }

        let full_vp = vp.w == 0 || vp.h == 0;
        let scr = if draw.vsh != 0 {
            [
                f32::from_bits(built.lin_rects[0]),
                f32::from_bits(built.lin_rects[1]),
                f32::from_bits(built.lin_rects[2]),
                f32::from_bits(built.lin_rects[3]),
            ]
        } else if built.rhw {
            [xs / aa_x, ys / aa_y, vp.offx, vp.offy]
        } else {
            let vx = if full_vp { 0.0 } else { vp.x as f32 };
            let vy = if full_vp { 0.0 } else { vp.y as f32 };
            let vw = if full_vp { guest_w } else { vp.w as f32 };
            let vh = if full_vp { guest_h } else { vp.h as f32 };
            [
                vw * 0.5 / aa_x,
                -vh * 0.5 / aa_y,
                (vx + vw * 0.5) / aa_x + vp.offx,
                (vy + vh * 0.5) / aa_y + vp.offy,
            ]
        };

        let mut min_depth = if built.zconst {
            built.zcv
        } else if draw.vsh == 0 && !built.rhw && !full_vp {
            vp.minz
        } else {
            0.0
        };
        let mut max_depth = if built.zconst {
            built.zcv
        } else if draw.vsh == 0 && !built.rhw && !full_vp {
            vp.maxz
        } else {
            1.0
        };
        let mut mvp = if draw.vsh != 0 { [0.0f32; 16] } else { self.state.mvp };
        if draw.vsh != 0 {
            let def = if pipe_key.vsh_key.fog_table != 0 { 0.0 } else { 1.0 };
            let rot = (vfirst % 6) as usize;
            for m in 0..6 {
                let f = if draw.fog_carry_on != 0 {
                    draw.fog_carry[(m + 6 - rot) % 6]
                } else {
                    f32::NAN
                };
                mvp[m] = if f.is_nan() { def } else { f };
            }
            let zfit = !built.wbuf && pipe_key.vsh_key.zfree == 0 && draw.zmax > draw.zmin;
            let mut zlo = if zfit { draw.zmin } else { 0.0 };
            let mut zhi = if zfit { draw.zmax } else { 1.0 };
            if built.zmove != 0.0 && zfit {
                zlo = zlo.max(-built.zmove);
                zhi = zhi.min(1.0 - built.zmove);
            }
            let zr = zfit && zhi > zlo && (zlo > 0.0 || zhi < 1.0);
            mvp[8] = if zr { zlo } else { 0.0 };
            mvp[9] = if zr { 1.0 / (zhi - zlo) } else { 0.0 };
            if zr {
                min_depth = (zlo + built.zmove).clamp(0.0, 1.0);
                max_depth = (zhi + built.zmove).clamp(0.0, 1.0);
            }
            let use_zinv = self.dev.caps().zinv
                && built.zcint
                && !built.wbuf
                && pipe_key.vsh_key.zfree == 0
                && draw.one_w == 0;
            mvp[7] = if use_zinv { 1.0 } else { 0.0 };
            if use_zinv {
                std::mem::swap(&mut min_depth, &mut max_depth);
            }
            if built.wbuf {
                let own = self.state.zclamp == 0 && draw.zmax > draw.zmin;
                mvp[7] = if own && draw.zscale > 0.0 {
                    draw.zmax / draw.zscale * (1.0 + 2.0f32.powi(-20))
                } else {
                    f32::MAX
                };
                if own && draw.zmin > 0.0 && draw.zscale > 0.0 {
                    mvp[8] = draw.zmin / draw.zscale * (1.0 - 2.0f32.powi(-20));
                }
                mvp[9] = if built.wfloat {
                    if built.f16 { WCUT_F16 } else { WCUT_F24 }
                } else if pipe_key.depth_fmt == vk::Format::D32_SFLOAT_S8_UINT {
                    WCUT_INT
                } else {
                    WCUT_NONE
                };
            }
        }

        let base_zscale = if built.wbuf && built.wff { draw.wscale } else { draw.zscale };
        let pc = PushConstants {
            mvp,
            vp: [
                2.0 * (if corner { 1.0 } else { aa_x }) / guest_w,
                -2.0 * (if corner { 1.0 } else { aa_y }) / guest_h,
            ],
            bump3,
            tex: *tex_words,
            tfactor: rs[RS_TEXTUREFACTOR],
            bumpl,
            alpha_ref: (rs[RS_ALPHAREF] & 0xFF) as f32 / 255.0,
            flags,
            zscale: base_zscale * (1.0 + built.zrel),
            fog_color: rs[RS_FOGCOLOR],
            fog: [
                f32::from_bits(rs[RS_FOGSTART]),
                f32::from_bits(rs[RS_FOGEND]),
                f32::from_bits(rs[RS_FOGDENSITY]),
                f32::from_bits(built.rect_fog_w),
            ],
            psc,
            scr,
            bump,
        };
        (pc, min_depth, max_depth)
    }

    fn alloc_dyn_bytes(&mut self, bytes: &[u8], align: u64) -> Option<u32> {
        let min_align = self
            .dev
            .props()
            .limits
            .min_uniform_buffer_offset_alignment
            .max(self.dev.props().limits.min_storage_buffer_offset_alignment)
            .max(align)
            .max(1);
        let slot_end = ((self.dyn_slot as u64) + 1) * DYN_RING_SLOT_BYTES;
        let aligned = self.dyn_off.div_ceil(min_align) * min_align;
        let end = aligned.checked_add(bytes.len() as u64)?;
        if end > slot_end {
            return None;
        }
        // SAFETY: Current slot's previous GPU work has completed and bounds
        // are checked against `slot_end <= dyn_buf.size()`.
        unsafe {
            self.dyn_buf.write_bytes(aligned as usize, bytes);
        }
        self.dyn_buf.flush(aligned, bytes.len() as u64);
        self.dyn_off = end;
        u32::try_from(aligned).ok()
    }

    fn upload_constants(
        &mut self,
        arena: &ArenaReader,
        draw: &HleCmdDraw,
    ) -> Option<(vk::DescriptorSet, u32)> {
        let is_vsh = draw.vsh != 0;
        let src_off = if is_vsh { draw.consts_off } else { draw.ff_ubo };
        let ubo_range = ((VSH_CONSTANTS + VSH_CUR_REGS) * 16) as u64;
        if self.set1_arena_set != vk::DescriptorSet::null()
            && src_off != HLE_DRAW_NO_UBO
            && src_off.is_multiple_of(self.ubo_align)
            && (u64::from(src_off) + ubo_range) <= arena.len() as u64
        {
            let bytes = if is_vsh { ubo_range } else { (FFU_COUNT * 16) as u64 };
            arena.flush(u64::from(src_off), bytes);
            return Some((self.set1_arena_set, src_off));
        }
        if src_off != HLE_DRAW_NO_UBO
            && let Some(&cached) = self.const_cache.get(&(is_vsh, src_off))
        {
            return Some((self.set1_set, cached));
        }
        let mut buf = [0u8; 4096];
        if is_vsh {
            let block_bytes = ((VSH_CONSTANTS + VSH_CUR_REGS) * 16) as u32;
            // SAFETY: Producer synchronized command-ring publication before draw.
            if let Some(src) = unsafe { arena.read_slice(draw.consts_off, block_bytes) } {
                buf[..src.len()].copy_from_slice(src);
            }
        } else if draw.ff_ubo != HLE_DRAW_NO_UBO {
            let ff_bytes = (FFU_COUNT * 16) as u32;
            // SAFETY: Producer synchronized command-ring publication before draw.
            if let Some(src) = unsafe { arena.read_slice(draw.ff_ubo, ff_bytes) } {
                buf[..src.len()].copy_from_slice(src);
            }
        }
        let off = self.alloc_dyn_bytes(&buf, 256)?;
        if src_off != HLE_DRAW_NO_UBO {
            self.const_cache.insert((is_vsh, src_off), off);
        }
        Some((self.set1_set, off))
    }

    fn upload_uber_cfg(
        &mut self,
        draw: &HleCmdDraw,
        pipe_key: &PipeKey,
        key_hash: u64,
    ) -> Option<u32> {
        let cache_key = (draw.vsh, key_hash);
        if let Some(&cached) = self.uber_cfg_cache.get(&cache_key) {
            return Some(cached);
        }
        let mut cfg = UberCfg::new();
        let nsteps = if draw.vsh != 0 {
            if let Some(slots) = self.vsh_progs.get(&draw.vsh) {
                if ffhw_is(slots) {
                    let _ = cfg.pack_ffhw(slots);
                    0
                } else {
                    cfg.pack_vsh(slots) as u32
                }
            } else {
                0
            }
        } else {
            0
        };
        cfg.pack_keys(&pipe_key.vsh_key, pipe_key.use_psh.then_some(&pipe_key.psh_key), nsteps);
        cfg.words[3] = if pipe_key.topology == vk::PrimitiveTopology::POINT_LIST {
            u32::from(pipe_key.psize)
        } else {
            0
        };
        let mut bytes = [0u8; UBER_BYTES];
        for (chunk, &w) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(cfg.as_slice()) {
            *chunk = w.to_ne_bytes();
        }
        let off = self.alloc_dyn_bytes(&bytes, 256)?;
        self.uber_cfg_cache.insert(cache_key, off);
        Some(off)
    }

    fn stage_arena_range(
        &mut self,
        arena: &ArenaReader,
        off: u32,
        len: u32,
        align: u64,
    ) -> Option<(vk::Buffer, u64)> {
        if len == 0 {
            return None;
        }
        if let Some(vk_buf) = arena.vk_buffer() {
            let start = u64::from(off);
            let count = u64::from(len);
            if start.checked_add(count)? <= arena.len() as u64 {
                arena.flush(start, count);
                return Some((vk_buf, start));
            }
            return None;
        }
        // SAFETY: Producer synchronized command-ring publication before draw.
        let src = unsafe { arena.read_slice(off, len) }?;
        self.stage_bytes(src, align)
    }

    fn stage_bytes(&mut self, src: &[u8], align: u64) -> Option<(vk::Buffer, u64)> {
        let a = align.max(1);
        let slot_end = ((self.dyn_slot as u64) + 1) * STAGE_BUF_SLOT_BYTES;
        let aligned = self.stage_off.div_ceil(a) * a;
        let end = aligned.checked_add(src.len() as u64)?;
        if end > slot_end {
            return None;
        }
        // SAFETY: Current slot's previous GPU work has completed and bounds
        // are checked against `slot_end`.
        unsafe {
            self.stage_buf.write_bytes(aligned as usize, src);
        }
        self.stage_buf.flush(aligned, src.len() as u64);
        self.stage_off = end;
        Some((self.stage_buf.buffer(), aligned))
    }

    fn stage_expanded_linear_fan(&mut self, count: u32) -> Option<(vk::Buffer, u64, u32)> {
        if count < 3 {
            return None;
        }
        let ntris = count - 2;
        let mut bytes = Vec::with_capacity((ntris as usize) * 12);
        for i in 0..ntris {
            bytes.extend_from_slice(&(i + 1).to_ne_bytes());
            bytes.extend_from_slice(&(i + 2).to_ne_bytes());
            bytes.extend_from_slice(&0u32.to_ne_bytes());
        }
        let (buf, off) = self.stage_bytes(&bytes, 4)?;
        Some((buf, off, ntris * 3))
    }

    fn stage_expanded_indexed_fan(
        &mut self,
        arena: &ArenaReader,
        ib_off: u32,
        count: u32,
    ) -> Option<(vk::Buffer, u64, u32)> {
        if count < 3 {
            return None;
        }
        // SAFETY: Producer synchronized command-ring publication before draw.
        let raw = unsafe { arena.read_slice(ib_off, count.saturating_mul(2)) }?;
        let chunks = raw.as_chunks::<2>().0;
        let idx0 = u16::from_le_bytes(chunks[0]);
        let ntris = (count - 2) as usize;
        let mut bytes = Vec::with_capacity(ntris * 6);
        for i in 0..ntris {
            let idx1 = u16::from_le_bytes(chunks[i + 1]);
            let idx2 = u16::from_le_bytes(chunks[i + 2]);
            bytes.extend_from_slice(&idx1.to_ne_bytes());
            bytes.extend_from_slice(&idx2.to_ne_bytes());
            bytes.extend_from_slice(&idx0.to_ne_bytes());
        }
        let (buf, off) = self.stage_bytes(&bytes, 4)?;
        Some((buf, off, (ntris * 3) as u32))
    }

    fn prepare_vertex_input(&mut self, req: VertexInputReq<'_>) -> PreparedVertexInput {
        let VertexInputReq {
            arena,
            guest_ram_vk,
            draw,
            pipe_key,
            decl_ad,
            cur_diffuse,
            using_uber,
        } = req;
        let mut bufs = [vk::Buffer::null(); HLE_DRAW_MAX_BIND];
        let mut offs = [0u64; HLE_DRAW_MAX_BIND];
        let mut strides_u32 = [0u32; HLE_DRAW_MAX_BIND];
        let mut nbinds = 0usize;
        let mut attrs = [vk::VertexInputAttributeDescription2EXT::default(); HLE_DRAW_ATTRS];
        let mut nattrs = 0usize;

        if draw.nbind > 0 {
            let nb = (draw.nbind as usize).min(HLE_DRAW_MAX_BIND);
            let copy_a = decl_ad.len().min(HLE_DRAW_ATTRS);
            attrs[..copy_a].copy_from_slice(&decl_ad[..copy_a]);
            nattrs = copy_a;
            let arena_vk = arena.vk_buffer();
            let arena_flush = arena_vk.is_some() && arena.needs_flush();
            let need_vert_count = (arena_vk.is_none() || arena_flush)
                && (guest_ram_vk.is_none() || (0..nb).any(|i| ((draw.guest_vb >> i) & 1) == 0));
            let vert_count = if !need_vert_count {
                0
            } else if draw.ib_off != u32::MAX {
                let ib_bytes = draw.count.saturating_mul(2);
                // SAFETY: Producer synchronized command-ring publication before draw.
                if let Some(raw) = unsafe { arena.read_slice(draw.ib_off, ib_bytes) } {
                    let mut max_i = 0u32;
                    for ch in raw.as_chunks::<2>().0 {
                        max_i = max_i.max(u32::from(u16::from_le_bytes(*ch)));
                    }
                    max_i + 1
                } else {
                    draw.count
                }
            } else {
                draw.count
            };
            for i in 0..nb {
                let stride = draw.bind_stride[i];
                strides_u32[nbinds] = stride;
                let is_guest = ((draw.guest_vb >> i) & 1) != 0;
                if is_guest && let Some(gr) = guest_ram_vk {
                    bufs[nbinds] = gr.buffer();
                    offs[nbinds] = u64::from(draw.bind_off[i]);
                } else if let Some(abuf) = arena_vk {
                    let off = u64::from(draw.bind_off[i]);
                    if off < arena.len() as u64 {
                        if arena_flush {
                            let min_end = decl_ad
                                .iter()
                                .filter(|a| a.binding == i as u32)
                                .map(|a| a.offset.saturating_add(16))
                                .max()
                                .unwrap_or(16);
                            let bytes = if stride == 0 {
                                u64::from(min_end)
                            } else {
                                u64::from(vert_count)
                                    .saturating_mul(u64::from(stride))
                                    .max(u64::from(min_end))
                            };
                            arena.flush(off, (arena.len() as u64 - off).min(bytes));
                        }
                        bufs[nbinds] = abuf;
                        offs[nbinds] = off;
                    } else {
                        bufs[nbinds] = self.stage_buf.buffer();
                        offs[nbinds] = 0;
                    }
                } else {
                    let min_end = decl_ad
                        .iter()
                        .filter(|a| a.binding == i as u32)
                        .map(|a| a.offset.saturating_add(16))
                        .max()
                        .unwrap_or(16);
                    let bytes = if stride == 0 {
                        min_end
                    } else {
                        vert_count.saturating_mul(stride).max(min_end)
                    };
                    if let Some((b, o)) = self.stage_arena_range(arena, draw.bind_off[i], bytes, 16)
                    {
                        bufs[nbinds] = b;
                        offs[nbinds] = o;
                    } else {
                        bufs[nbinds] = self.stage_buf.buffer();
                        offs[nbinds] = 0;
                    }
                }
                nbinds += 1;
            }
        } else {
            let fvf_stride = if draw.imm != 0 {
                if draw.stride != 0 { draw.stride } else { 8 * 16 }
            } else if draw.stride != 0 {
                draw.stride
            } else {
                build_fvf_attrs(draw.fvf).1
            };
            strides_u32[0] = fvf_stride;
            if draw.imm != 0 {
                let fvf = pipe_key.ff_vs.fvf;
                let mut used = [false; 8];
                used[0] = true;
                used[1] = (fvf & FVF_NORMAL) != 0;
                used[2] = (fvf & FVF_DIFFUSE) != 0;
                used[3] = (fvf & FVF_SPECULAR) != 0;
                let ntc = ((fvf & FVF_TEXCOUNT_MASK) >> FVF_TEXCOUNT_SHIFT).min(4) as usize;
                for u in &mut used[4..4 + ntc] {
                    *u = true;
                }
                for (loc, &u) in used.iter().enumerate() {
                    if u {
                        attrs[nattrs] = vk::VertexInputAttributeDescription2EXT::default()
                            .location(loc as u32)
                            .binding(0)
                            .format(vk::Format::R32G32B32A32_SFLOAT)
                            .offset((loc as u32) * 16);
                        nattrs += 1;
                    }
                }
            } else {
                for a in build_fvf_attrs(draw.fvf).0 {
                    if nattrs < HLE_DRAW_ATTRS {
                        attrs[nattrs] = vk::VertexInputAttributeDescription2EXT::default()
                            .location(a.location)
                            .binding(a.binding)
                            .format(a.format)
                            .offset(a.offset);
                        nattrs += 1;
                    }
                }
            }
            let is_guest = (draw.guest_vb & HLE_DRAW_GUEST_FVF) != 0;
            if is_guest && let Some(gr) = guest_ram_vk {
                bufs[0] = gr.buffer();
                offs[0] = u64::from(draw.vb_off);
            } else {
                if let Some((b, o)) =
                    self.stage_arena_range(arena, draw.vb_off, draw.vb_len.max(16), 16)
                {
                    bufs[0] = b;
                    offs[0] = o;
                } else {
                    bufs[0] = self.stage_buf.buffer();
                    offs[0] = 0;
                }
            }
            nbinds = 1;
            if cur_diffuse && nattrs < HLE_DRAW_ATTRS && nbinds < HLE_DRAW_MAX_BIND {
                attrs[nattrs] = vk::VertexInputAttributeDescription2EXT::default()
                    .location(2)
                    .binding(1)
                    .format(vk::Format::R32G32B32A32_SFLOAT)
                    .offset(0);
                nattrs += 1;
                strides_u32[nbinds] = 0;
                if let Some((b, o)) =
                    self.stage_arena_range(arena, draw.diffuse_cur.saturating_sub(1), 16, 16)
                {
                    bufs[nbinds] = b;
                    offs[nbinds] = o;
                } else {
                    bufs[nbinds] = self.stage_buf.buffer();
                    offs[nbinds] = 0;
                }
                nbinds += 1;
            }
        }

        let vfirst = first_vertex(&strides_u32[..nbinds], &mut offs[..nbinds]);

        let mut bindings = [vk::VertexInputBindingDescription2EXT::default(); HLE_DRAW_MAX_BIND];
        for i in 0..nbinds {
            bindings[i] = vk::VertexInputBindingDescription2EXT::default()
                .binding(i as u32)
                .stride(strides_u32[i])
                .input_rate(vk::VertexInputRate::VERTEX)
                .divisor(1);
        }

        if using_uber {
            let mut have = 0u32;
            for a in &mut attrs[..nattrs] {
                a.format = self.builder.uber_vfmt(a.format);
                if a.location < 32 {
                    have |= 1u32 << a.location;
                }
            }
            if (have & 0xFFFF) != 0xFFFF && nbinds < HLE_DRAW_MAX_BIND {
                let b = nbinds as u32;
                bindings[nbinds] = vk::VertexInputBindingDescription2EXT::default()
                    .binding(b)
                    .stride(0)
                    .input_rate(vk::VertexInputRate::VERTEX)
                    .divisor(1);
                bufs[nbinds] = self.stage_buf.buffer();
                offs[nbinds] = 0;
                strides_u32[nbinds] = 0;
                nbinds += 1;
                for l in 0..16u32 {
                    if ((have >> l) & 1) == 0 && nattrs < HLE_DRAW_ATTRS {
                        attrs[nattrs] = vk::VertexInputAttributeDescription2EXT::default()
                            .location(l)
                            .binding(b)
                            .format(vk::Format::R32G32B32A32_SFLOAT)
                            .offset(0);
                        nattrs += 1;
                    }
                }
            }
        }

        let mut strides_u64 = [0u64; HLE_DRAW_MAX_BIND];
        for i in 0..nbinds {
            strides_u64[i] = u64::from(strides_u32[i]);
        }
        PreparedVertexInput {
            vfirst,
            nbinds,
            nattrs,
            vbind_descs: bindings,
            vattr_descs: attrs,
            vbufs: bufs,
            voffs: offs,
            vstrides: strides_u64,
        }
    }
}

#[derive(Clone)]
struct BuiltDrawState {
    pipe_key: PipeKey,
    pipe_key2: Option<Box<PipeKey>>,
    topo_class: u8,
    rhw: bool,
    ff_ubo: bool,
    cur_diffuse: bool,
    wff: bool,
    wbuf: bool,
    wfloat: bool,
    f16: bool,
    zcint: bool,
    zconst: bool,
    zcv: f32,
    zmove: f32,
    zrel: f32,
    two_d: bool,
    orig_blend: (u32, u32, u32),
    cull_mode: u8,
    front_face_ccw: bool,
    depth_test: bool,
    depth_write: bool,
    depth_op: u8,
    stencil_enable: bool,
    stencil_func: u8,
    stencil_fail: u8,
    stencil_zfail: u8,
    stencil_pass: u8,
    raster_bias: bool,
    zofs: f32,
    zslope: f32,
    shader_bias: bool,
    shader_zofs: f32,
    shader_zslope: f32,
    lin_rects: [u32; 4],
    rect_fog_w: u32,
}

fn first_vertex(strides: &[u32], offs: &mut [u64]) -> u32 {
    let mut q: Option<u64> = None;
    for (&st, &off) in strides.iter().zip(offs.iter()) {
        if st != 0 {
            let qi = off / u64::from(st);
            if let Some(prev) = q
                && prev != qi
            {
                return 0;
            }
            q = Some(qi);
        }
    }
    let Some(q) = q else {
        return 0;
    };
    if q > i32::MAX as u64 {
        return 0;
    }
    for (&st, off) in strides.iter().zip(offs.iter_mut()) {
        if st != 0 {
            *off -= q * u64::from(st);
        }
    }
    q as u32
}

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let shift = (14 - half_exp) as u32;
        let m = mant | 0x0080_0000;
        return sign | (((m >> shift) + ((m >> (shift - 1)) & 1)) as u16);
    }
    let base = sign | ((half_exp as u16) << 10) | ((mant >> 13) as u16);
    base.wrapping_add(((mant >> 12) & 1) as u16)
}

fn stage_color_sign(src_xfmt: u32, cs: u32) -> (u32, bool) {
    let (xor_mask, eff) = crate::tex::tex_sign_xor(src_xfmt, cs);
    if xor_mask != 0 { (eff, true) } else { (cs, false) }
}

fn pack_half2(a: f32, b: f32) -> u32 {
    u32::from(f32_to_f16(a)) | (u32::from(f32_to_f16(b)) << 16)
}

fn unpack_d3d_color(argb: u32) -> [f32; 4] {
    [
        ((argb >> 16) & 0xFF) as f32 / 255.0,
        ((argb >> 8) & 0xFF) as f32 / 255.0,
        (argb & 0xFF) as f32 / 255.0,
        ((argb >> 24) & 0xFF) as f32 / 255.0,
    ]
}

fn push_constants_bytes(pc: &PushConstants) -> [u8; PUSH_CONSTANTS_SIZE] {
    let mut out = [0u8; PUSH_CONSTANTS_SIZE];
    let mut off = 0usize;
    let mut put_u32 = |v: u32| {
        out[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        off += 4;
    };
    for &f in &pc.mvp {
        put_u32(f.to_bits());
    }
    for &f in &pc.vp {
        put_u32(f.to_bits());
    }
    for &u in &pc.bump3 {
        put_u32(u);
    }
    for &u in &pc.tex {
        put_u32(u);
    }
    put_u32(pc.tfactor);
    for &u in &pc.bumpl {
        put_u32(u);
    }
    put_u32(pc.alpha_ref.to_bits());
    put_u32(pc.flags);
    put_u32(pc.zscale.to_bits());
    put_u32(pc.fog_color);
    for &f in &pc.fog {
        put_u32(f.to_bits());
    }
    for &u in &pc.psc {
        put_u32(u);
    }
    for &f in &pc.scr {
        put_u32(f.to_bits());
    }
    for &u in &pc.bump {
        put_u32(u);
    }
    debug_assert_eq!(off, PUSH_CONSTANTS_SIZE);
    out
}

fn create_snap_image(
    dev: &VkDevice,
    w: u32,
    h: u32,
    fmt: vk::Format,
    swz: u32,
    is_depth: bool,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), vk::Result> {
    let d = dev.device();
    let ici = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(fmt)
        .extent(vk::Extent3D { width: w, height: h, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // SAFETY: Valid image create info on `dev`.
    let img = unsafe { d.create_image(&ici, None) }?;
    // SAFETY: `img` is a valid unbound image on `dev`.
    let mem = match unsafe { dev.allocate_image_memory(img, "memory (target copy)") } {
        Ok(m) => m,
        Err(e) => {
            // SAFETY: Cleanup unbound image.
            unsafe { d.destroy_image(img, None) };
            return Err(e);
        }
    };
    let vci = vk::ImageViewCreateInfo::default()
        .image(img)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(fmt)
        .components(DrawEngine::swz_components(swz))
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: if is_depth {
                vk::ImageAspectFlags::DEPTH
            } else {
                vk::ImageAspectFlags::COLOR
            },
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    // SAFETY: `img` is bound and valid on `dev`.
    let view = match unsafe { d.create_image_view(&vci, None) } {
        Ok(v) => v,
        Err(e) => {
            // SAFETY: Cleanup on view failure.
            unsafe {
                d.destroy_image(img, None);
                d.free_memory(mem, None);
            }
            return Err(e);
        }
    };
    Ok((img, mem, view))
}

fn create_gcopy_image(
    dev: &VkDevice,
    w: u32,
    h: u32,
    fmt: vk::Format,
    swz: u32,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView, vk::ImageView), vk::Result> {
    let d = dev.device();
    let ici = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(fmt)
        .extent(vk::Extent3D { width: w, height: h, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // SAFETY: Valid image create info on `dev`.
    let img = unsafe { d.create_image(&ici, None) }?;
    // SAFETY: `img` is a valid unbound image on `dev`.
    let mem = match unsafe { dev.allocate_image_memory(img, "memory (guest copy)") } {
        Ok(m) => m,
        Err(e) => {
            // SAFETY: Cleanup unbound image.
            unsafe { d.destroy_image(img, None) };
            return Err(e);
        }
    };
    let vci = vk::ImageViewCreateInfo::default()
        .image(img)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(fmt)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    // SAFETY: `img` is bound and valid on `dev`.
    let view = match unsafe { d.create_image_view(&vci, None) } {
        Ok(v) => v,
        Err(e) => {
            // SAFETY: Cleanup on view failure.
            unsafe {
                d.destroy_image(img, None);
                d.free_memory(mem, None);
            }
            return Err(e);
        }
    };
    let sview = if swz != 0 {
        let svci = vci.components(DrawEngine::swz_components(swz));
        // SAFETY: `img` is bound and valid on `dev`.
        match unsafe { d.create_image_view(&svci, None) } {
            Ok(v) => v,
            Err(e) => {
                // SAFETY: Cleanup on sview failure.
                unsafe {
                    d.destroy_image_view(view, None);
                    d.destroy_image(img, None);
                    d.free_memory(mem, None);
                }
                return Err(e);
            }
        }
    } else {
        view
    };
    Ok((img, mem, view, sview))
}

fn create_dummy_image(
    dev: &VkDevice,
    cube: bool,
    volume: bool,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), vk::Result> {
    let d = dev.device();
    let layers = if cube { 6 } else { 1 };
    let ici = vk::ImageCreateInfo::default()
        .flags(if cube {
            vk::ImageCreateFlags::CUBE_COMPATIBLE
        } else {
            vk::ImageCreateFlags::empty()
        })
        .image_type(if volume { vk::ImageType::TYPE_3D } else { vk::ImageType::TYPE_2D })
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D { width: 1, height: 1, depth: 1 })
        .mip_levels(1)
        .array_layers(layers)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // SAFETY: Valid image create info on `dev`.
    let img = unsafe { d.create_image(&ici, None) }?;
    // SAFETY: `img` is a valid unbound image on `dev`.
    let mem = match unsafe { dev.allocate_image_memory(img, "memory (dummy texture)") } {
        Ok(m) => m,
        Err(e) => {
            // SAFETY: Cleanup unbound image.
            unsafe { d.destroy_image(img, None) };
            return Err(e);
        }
    };
    let vci = vk::ImageViewCreateInfo::default()
        .image(img)
        .view_type(if volume {
            vk::ImageViewType::TYPE_3D
        } else if cube {
            vk::ImageViewType::CUBE
        } else {
            vk::ImageViewType::TYPE_2D
        })
        .format(vk::Format::R8G8B8A8_UNORM)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: layers,
        });
    // SAFETY: `img` is bound and valid on `dev`.
    let view = match unsafe { d.create_image_view(&vci, None) } {
        Ok(v) => v,
        Err(e) => {
            // SAFETY: Cleanup failed view creation.
            unsafe {
                d.destroy_image(img, None);
                d.free_memory(mem, None);
            }
            return Err(e);
        }
    };
    Ok((img, mem, view))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipe_key_serializes_and_deserializes_losslessly() {
        let mut k = PipeKey {
            vsh_hash: 0xDEAD_BEEF_CAFE_BABE,
            use_vsh: true,
            use_psh: true,
            color_fmt: vk::Format::B8G8R8A8_UNORM,
            depth_fmt: vk::Format::D24_UNORM_S8_UINT,
            has_stencil: true,
            topology: vk::PrimitiveTopology::TRIANGLE_STRIP,
            blend_enable: true,
            src_blend: vk::BlendFactor::SRC_ALPHA.as_raw() as u8,
            dst_blend: vk::BlendFactor::ONE_MINUS_SRC_ALPHA.as_raw() as u8,
            blend_op: vk::BlendOp::ADD.as_raw() as u8,
            color_write_mask: 0x7,
            cull_mode: 2,
            fill_mode: 0,
            depth_test: true,
            depth_write: true,
            depth_op: vk::CompareOp::LESS_OR_EQUAL.as_raw() as u8,
            stencil_enable: true,
            nbind: 2,
            fvf: 0x142,
            imm: false,
            ..PipeKey::default()
        };
        k.vattr[0] = 0x0000_0032;
        k.vstrides[0] = 32;
        k.vstrides[1] = 16;
        k.psh_key.count = 0x0001_0001;
        k.psh_key.shadow_col = 0b0101;
        k.psh_key.two_side = 1;
        k.logic_op = 0x150A;
        k.psize = 24;

        let bytes = k.to_bytes();
        let back = PipeKey::from_bytes(&bytes).expect("round-trip key");
        assert_eq!(back, k);
        assert_eq!(back.key_hash(), k.key_hash());
    }

    #[test]
    fn cylwrap_text_emits_cyl_outputs_for_wrapped_stages() {
        let vs = "\
#version 450
layout(location = 2) out vec4 vTex0;
layout(location = 3) out vec4 vTex1;
void main() {
  vTex0 = vec4(0.5);
  vTex1 = vec4(0.5);
}
";
        // Stage 0 U+V (bits 22 and 23) + Stage 1 U only (bit 24).
        let input_tex = (1u32 << 22) | (1u32 << 23) | (1u32 << 24);
        let rewritten = cylwrap_text(vs, input_tex).expect("cylwrap rewrite");
        assert!(rewritten.contains("void xbmn()"));
        assert!(rewritten.contains("layout(location = 24) out vec4 vCyl0;"));
        assert!(rewritten.contains("layout(location = 25) out vec4 vCyl1;"));
        assert!(!rewritten.contains("vCyl2"));
        assert!(rewritten.contains("vCyl0 = vec4(fract(vTex0.xy), fract(vTex0.xy + 0.5));"));
    }

    #[test]
    fn topology_and_vattr_format_respect_moltenvk_and_caps() {
        let mvk_q = GpuQuirks::TRIANGLE_FANS_AS_LISTS;
        assert_eq!(
            resolve_topology(vk::PrimitiveTopology::TRIANGLE_FAN.as_raw() as u32, mvk_q),
            (vk::PrimitiveTopology::TRIANGLE_LIST, true)
        );
        assert_eq!(
            resolve_topology(vk::PrimitiveTopology::TRIANGLE_FAN.as_raw() as u32, GpuQuirks::NONE),
            (vk::PrimitiveTopology::TRIANGLE_FAN, false)
        );

        let caps_full = GpuCaps { vfmt3: true, sscaled: true, ..GpuCaps::default() };
        let caps_min = GpuCaps { vfmt3: false, sscaled: false, ..GpuCaps::default() };
        assert_eq!(
            nv2a_vattr_vk_format((3 << 4) | VAT_F, &caps_full),
            vk::Format::R32G32B32_SFLOAT
        );
        assert_eq!(
            nv2a_vattr_vk_format((3 << 4) | VAT_UB_OGL, &caps_full),
            vk::Format::R8G8B8_UNORM
        );
        assert_eq!(
            nv2a_vattr_vk_format((3 << 4) | VAT_UB_OGL, &caps_min),
            vk::Format::R8G8B8A8_UNORM
        );
        assert_eq!(
            nv2a_vattr_vk_format((2 << 4) | VAT_S32K, &caps_full),
            vk::Format::R16G16_SSCALED
        );
        assert_eq!(nv2a_vattr_vk_format((2 << 4) | VAT_S32K, &caps_min), vk::Format::R16G16_SINT);
    }

    #[test]
    fn stage_color_sign_uses_original_guest_format_for_pre_flip_flag() {
        use crate::tex::{XFMT_A4R4G4B4, XFMT_A8R8G8B8, XFMT_DXT5, XFMT_P8, XFMT_R6G5B5};

        // Software-decoded DXT, P8, and A4R4G4B4 texels are never XORed by 0x80
        // even when staged as A8R8G8B8, so `flipped` must remain false.
        assert_eq!(stage_color_sign(XFMT_DXT5, 0b1110), (0b1110, false));
        assert_eq!(stage_color_sign(XFMT_P8, 0b1111), (0b1111, false));
        assert_eq!(stage_color_sign(XFMT_A4R4G4B4, 0b1110), (0b1110, false));

        // Pre-flipped formats set `flipped` and mask effective channels accurately.
        assert_eq!(stage_color_sign(XFMT_A8R8G8B8, 0b1110), (0b1110, true));
        // R6G5B5 has no alpha channel, so requesting signed alpha must not flip bit 0.
        assert_eq!(stage_color_sign(XFMT_R6G5B5, 0b1111), (0b1110, true));
    }

    #[test]
    fn build_rank_orders_fullscreen_passes_before_depth_laying_geometry() {
        let fullscreen = HleCmdDraw { count: 4, ..Default::default() };
        let big_mesh = HleCmdDraw { count: 2000, ..Default::default() };
        let small_mesh = HleCmdDraw { count: 24, ..Default::default() };
        assert!(build_rank(&fullscreen, false) < build_rank(&big_mesh, false));
        assert!(build_rank(&big_mesh, false) < build_rank(&small_mesh, true));
        assert!(build_rank(&small_mesh, true) < build_rank(&big_mesh, true));
    }

    #[test]
    fn fixed_gen_keys_distinguish_rewritten_slots_and_retire_after_in_flight_frames() {
        use ash::vk::Handle;
        let k1 = FixedKey { ids: [1, 0, 0, 0], smps: [vk::Sampler::null(); 4] };
        let k2 = FixedKey { ids: [2, 0, 0, 0], smps: [vk::Sampler::null(); 4] };
        assert_ne!(k1, k2);

        let mut gens: [FixedGen; FRAMES_IN_FLIGHT] = std::array::from_fn(|_| FixedGen::default());
        gens[0].sets.insert(k1, vk::DescriptorSet::from_raw(77));
        // Retire generation 0 after FRAMES_IN_FLIGHT new recordings.
        gens[0].retire = FRAMES_IN_FLIGHT as u32;
        for step in 0..FRAMES_IN_FLIGHT {
            for g in &mut gens {
                if g.retire > 0 {
                    g.retire -= 1;
                    if g.retire == 0 {
                        g.sets.clear();
                        g.cur_pool = 0;
                    }
                }
            }
            if step + 1 < FRAMES_IN_FLIGHT {
                assert!(gens[0].sets.contains_key(&k1));
            }
        }
        assert!(gens[0].sets.is_empty());
        assert_eq!(gens[0].retire, 0);
    }
}

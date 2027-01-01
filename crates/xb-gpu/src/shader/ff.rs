//! Fixed-function GLSL 4.50 generators for D3D8 and NV2A hardware paths.
//!
//! Provides two fixed-function pipelines:
//! - D3D8 fixed-function vertex and pixel stages ([`FfVsKey`], [`FfPsKey`],
//!   [`ff_gen_vs`], [`ff_gen_fs`]) driven by FVF flags, lighting/blending/texgen
//!   state, and `D3DTOP_*` texture-stage cascades.
//! - NV2A Kelvin hardware fixed-function vertex stage ([`FfhwKey`],
//!   [`ffhw_gen_vs`], [`ffhw_specular_power`]) driven directly by hardware
//!   method state packed into 3 program slots and wrapped by the vertex-program
//!   epilogue ([`super::vsh::vsh_gen_wrap`]).

use std::fmt::Write as _;

use super::vsh::{VshKey, vsh_gen_wrap_pts};
use super::{
    ALPHA_CMP_GLSL, FB_ZEQ, NVPROJ_GLSL, SNAP_OUT_GLSL, ShaderGenOpts, UNSNAP_GLSL, WBUF_CALC_GLSL,
    WBUF_IN_GLSL, WBUF_STORE_GLSL, ZCLAMP_GLSL, ZEQ_DECL_GLSL, ZW_NUDGE_GLSL, aa_corner_glsl,
    glsl_fixed_slots, glsl_lod_bias, push_glsl, signed_blend_glsl, subpixel_glsl, texel_edge_glsl,
    zeq_test_glsl, zeq_wtest_glsl,
};

// ---- Xbox FVF bits (D3DFVF_*) ----

/// FVF mask for vertex position format.
pub const FVF_POSITION_MASK: u32 = 0x00E;
/// FVF untransformed 3D position (`D3DFVF_XYZ`).
pub const FVF_XYZ: u32 = 0x002;
/// FVF pre-transformed screen-space position with reciprocal homogeneous W
/// (`D3DFVF_XYZRHW`).
pub const FVF_XYZRHW: u32 = 0x004;
/// FVF vertex normal (`D3DFVF_NORMAL`).
pub const FVF_NORMAL: u32 = 0x010;
/// FVF per-vertex point size (`D3DFVF_PSIZE`).
pub const FVF_PSIZE: u32 = 0x020;
/// FVF diffuse vertex color (`D3DFVF_DIFFUSE`).
pub const FVF_DIFFUSE: u32 = 0x040;
/// FVF specular vertex color (`D3DFVF_SPECULAR`).
pub const FVF_SPECULAR: u32 = 0x080;
/// FVF mask for the texture coordinate count field.
pub const FVF_TEXCOUNT_MASK: u32 = 0xF00;
/// Bit shift of the FVF texture coordinate count field.
pub const FVF_TEXCOUNT_SHIFT: u32 = 8;

/// Returns the component count (`1..=4`) of texture coordinate set `i` in `fvf`.
#[inline]
#[must_use]
pub const fn fvf_tex_size(fvf: u32, i: u32) -> u32 {
    const SIZES: [u32; 4] = [2, 3, 4, 1];
    SIZES[((fvf >> (16 + 2 * i)) & 3) as usize]
}

// ---- D3D8 fixed-function constants ----

/// Number of fixed-function texture stages on NV2A.
pub const FF_STAGES: usize = 4;
/// Texture stage used by `POINTSPRITEENABLE` (stage 3 in D3D8, mapped to stage
/// 0 in FF keys).
pub const FF_SPRITE_STAGE: usize = 3;
/// Maximum number of fixed-function lights.
pub const FF_LIGHTS: usize = 8;

/// Texture-coordinate generation: pass through vertex texture coordinates.
pub const TCI_PASSTHRU: u8 = 0;
/// Texture-coordinate generation: camera-space normal.
pub const TCI_CAMERANORMAL: u8 = 1;
/// Texture-coordinate generation: camera-space position.
pub const TCI_CAMERAPOSITION: u8 = 2;
/// Texture-coordinate generation: camera-space reflection vector.
pub const TCI_CAMERAREFLECTION: u8 = 3;
/// Texture-coordinate generation: spherical environment map.
pub const TCI_SPHEREMAP: u8 = 4;

/// Fog distance source: disabled (eye depth fallback without fog block).
pub const FOG_SRC_OFF: u8 = 0;
/// Fog distance source: planar eye depth (`abs(ePos.z)`).
pub const FOG_SRC_PLANAR: u8 = 1;
/// Fog distance source: radial eye distance (`length(ePos)`).
pub const FOG_SRC_RADIAL: u8 = 2;
/// Fog distance source: vertex specular alpha (`FOGTABLEMODE == NONE`).
pub const FOG_SRC_SPEC_ALPHA: u8 = 3;

/// Fixed-function point light (`D3DLIGHT_POINT`).
pub const LIGHT_POINT: u8 = 1;
/// Fixed-function spot light (`D3DLIGHT_SPOT`).
pub const LIGHT_SPOT: u8 = 2;
/// Fixed-function directional light (`D3DLIGHT_DIRECTIONAL`).
pub const LIGHT_DIRECTIONAL: u8 = 3;

// ---- Fixed-function UBO vec4 slot indices (set 1, binding 0) ----

/// UBO vec4 base slot: `world0 * view` column-major `mat4`.
pub const FFU_WV: u32 = 0;
/// UBO vec4 base slot: projection column-major `mat4`.
pub const FFU_PROJ: u32 = 4;
/// UBO vec4 base slot: inverse transpose of `WV` (3 columns).
pub const FFU_NORMAL: u32 = 8;
/// UBO vec4 slot: scene ambient color (`D3DRS_AMBIENT`).
pub const FFU_AMBIENT: u32 = 11;
/// UBO vec4 base slot: material diffuse, ambient, specular, emissive, `(power)`.
pub const FFU_MATERIAL: u32 = 12;
/// UBO vec4 base slot: per-light data (7 vec4 per light).
pub const FFU_LIGHTS: u32 = 20;
/// UBO vec4 base slot: 4 texture matrices (column-major `mat4` each).
pub const FFU_TEXMAT: u32 = 76;
/// UBO vec4 base slot: vertex blend matrices `worldN * view` for `N = 1..3`.
pub const FFU_BLEND: u32 = 92;
/// UBO vec4 base slot: point-size parameters (2 vec4).
pub const FFU_POINT: u32 = 104;
/// Total vec4 slots in the D3D8 fixed-function UBO.
pub const FFU_COUNT: usize = 106;
/// Vec4 stride per light in `FFU_LIGHTS`.
pub const FFU_LIGHT_VEC4: u32 = 7;

// ---- D3DTOP constants ----

/// Texture stage disabled (`D3DTOP_DISABLE`).
pub const TOP_DISABLE: u32 = 1;
/// Select arg1 (`D3DTOP_SELECTARG1`).
pub const TOP_SELECTARG1: u32 = 2;
/// Select arg2 (`D3DTOP_SELECTARG2`).
pub const TOP_SELECTARG2: u32 = 3;
/// Multiply arg1 and arg2 (`D3DTOP_MODULATE`).
pub const TOP_MODULATE: u32 = 4;
/// Multiply arg1 and arg2 by 2 (`D3DTOP_MODULATE2X`).
pub const TOP_MODULATE2X: u32 = 5;
/// Multiply arg1 and arg2 by 4 (`D3DTOP_MODULATE4X`).
pub const TOP_MODULATE4X: u32 = 6;
/// Add arg1 and arg2 (`D3DTOP_ADD`).
pub const TOP_ADD: u32 = 7;
/// Add arg1 and arg2 minus 0.5 (`D3DTOP_ADDSIGNED`).
pub const TOP_ADDSIGNED: u32 = 8;
/// `2 * (arg1 + arg2 - 0.5)` (`D3DTOP_ADDSIGNED2X`).
pub const TOP_ADDSIGNED2X: u32 = 9;
/// Subtract arg2 from arg1 (`D3DTOP_SUBTRACT`).
pub const TOP_SUBTRACT: u32 = 10;
/// `arg1 + arg2 * (1 - arg1)` (`D3DTOP_ADDSMOOTH`).
pub const TOP_ADDSMOOTH: u32 = 11;
/// Linear blend by diffuse alpha (`D3DTOP_BLENDDIFFUSEALPHA`).
pub const TOP_BLENDDIFFUSEALPHA: u32 = 12;
/// Linear blend by current alpha (`D3DTOP_BLENDCURRENTALPHA`).
pub const TOP_BLENDCURRENTALPHA: u32 = 13;
/// Linear blend by texture alpha (`D3DTOP_BLENDTEXTUREALPHA`).
pub const TOP_BLENDTEXTUREALPHA: u32 = 14;
/// Linear blend by texture-factor alpha (`D3DTOP_BLENDFACTORALPHA`).
pub const TOP_BLENDFACTORALPHA: u32 = 15;
/// Pre-multiplied texture alpha blend (`D3DTOP_BLENDTEXTUREALPHAPM`).
pub const TOP_BLENDTEXTUREALPHAPM: u32 = 16;
/// Pre-modulate with next stage (`D3DTOP_PREMODULATE`).
pub const TOP_PREMODULATE: u32 = 17;
/// `arg1 + arg1.a * arg2` (`D3DTOP_MODULATEALPHA_ADDCOLOR`).
pub const TOP_MODULATEALPHA_ADDCOLOR: u32 = 18;
/// `arg1 * arg2 + arg1.a` (`D3DTOP_MODULATECOLOR_ADDALPHA`).
pub const TOP_MODULATECOLOR_ADDALPHA: u32 = 19;
/// `arg1 + (1 - arg1.a) * arg2` (`D3DTOP_MODULATEINVALPHA_ADDCOLOR`).
pub const TOP_MODULATEINVALPHA_ADDCOLOR: u32 = 20;
/// `(1 - arg1) * arg2 + arg1.a` (`D3DTOP_MODULATEINVCOLOR_ADDALPHA`).
pub const TOP_MODULATEINVCOLOR_ADDALPHA: u32 = 21;
/// Signed 3-component dot product (`D3DTOP_DOTPRODUCT3`).
pub const TOP_DOTPRODUCT3: u32 = 22;
/// `arg0 + arg1 * arg2` (`D3DTOP_MULTIPLYADD`).
pub const TOP_MULTIPLYADD: u32 = 23;
/// `mix(arg2, arg1, arg0)` (`D3DTOP_LERP`).
pub const TOP_LERP: u32 = 24;
/// Bump-environment map (`D3DTOP_BUMPENVMAP`).
pub const TOP_BUMPENVMAP: u32 = 25;
/// Bump-environment map with luminance (`D3DTOP_BUMPENVMAPLUMINANCE`).
pub const TOP_BUMPENVMAPLUMINANCE: u32 = 26;

// ---- D3DTA constants ----

/// Mask extracting the argument source selector (`D3DTA_SELECTMASK`).
pub const TA_SELECTMASK: u32 = 0x0F;
/// Argument source: vertex diffuse color (`D3DTA_DIFFUSE`).
pub const TA_DIFFUSE: u32 = 0;
/// Argument source: previous stage output (`D3DTA_CURRENT`).
pub const TA_CURRENT: u32 = 1;
/// Argument source: current stage texture (`D3DTA_TEXTURE`).
pub const TA_TEXTURE: u32 = 2;
/// Argument source: `D3DRS_TEXTUREFACTOR` (`D3DTA_TFACTOR`).
pub const TA_TFACTOR: u32 = 3;
/// Argument source: vertex specular color (`D3DTA_SPECULAR`).
pub const TA_SPECULAR: u32 = 4;
/// Argument source: temporary register (`D3DTA_TEMP`).
pub const TA_TEMP: u32 = 5;
/// Argument modifier: `1 - arg` (`D3DTA_COMPLEMENT`).
pub const TA_COMPLEMENT: u32 = 0x10;
/// Argument modifier: replicate alpha to RGB (`D3DTA_ALPHAREPLICATE`).
pub const TA_ALPHAREPLICATE: u32 = 0x20;

/// Uniform-block payload (`FFU_COUNT` vec4 slots) for D3D8 fixed-function
/// vertex shaders.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct FfConsts {
    /// Raw vec4 slots indexed by `FFU_*` constants.
    pub slots: [[f32; 4]; FFU_COUNT],
}

impl Default for FfConsts {
    fn default() -> Self {
        Self { slots: [[0.0; 4]; FFU_COUNT] }
    }
}

/// D3D8 fixed-function vertex shader pipeline key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FfVsKey {
    /// Vertex format bitmask (`FVF_*`).
    pub fvf: u32,
    /// `D3DTSS_TEXCOORDINDEX` low 3 bits per stage.
    pub texcoord: [u8; FF_STAGES],
    /// `TCI_*` texture-coordinate generation mode per stage.
    pub texgen: [u8; FF_STAGES],
    /// Texture transform per stage: low 4 bits = count (`0` off), bit 4 (`0x10`)
    /// = projected.
    pub texxform: [u8; FF_STAGES],
    /// Number of texture coordinate outputs emitted (`0..=4`).
    pub ntex: u8,
    /// Non-zero for flat shading (`D3DSHADE_FLAT`).
    pub flat: u8,
    /// Non-zero when fixed-function lighting is enabled.
    pub lighting: u8,
    /// Number of active lights (`0..=8`).
    pub nlights: u8,
    /// Light types (`LIGHT_POINT`, `LIGHT_SPOT`, `LIGHT_DIRECTIONAL`).
    pub light_type: [u8; FF_LIGHTS],
    /// Non-zero when specular highlights are enabled.
    pub specular: u8,
    /// Non-zero for local viewer specular half-vector calculation.
    pub local_viewer: u8,
    /// Non-zero to normalize eye-space vertex normals.
    pub normalize: u8,
    /// Non-zero when `D3DRS_COLORVERTEX` is enabled.
    pub colorvertex: u8,
    /// Material sources for `[diffuse, ambient, specular, emissive]`: `0`
    /// material, `1` vertex diffuse, `2` vertex specular.
    pub src: [u8; 4],
    /// Vertex blending matrix count (`0` off, `2..=4`).
    pub blend: u8,
    /// Non-zero when the final blend weight is `1 - sum(other weights)`.
    pub blend_mix: u8,
    /// Fog distance source (`FOG_SRC_*`).
    pub fog_src: u8,
    /// Point-list sizing: `0` off, `1` fixed/per-vertex, `2` distance-scaled.
    pub points: u8,
    /// Non-zero when W-buffering is enabled (emits `vW`).
    pub wbuf: u8,
    /// Non-zero when vertex normal is packed `11:11:10` CMP fetched as `uvec2`.
    pub cmp_normal: u8,
    /// Non-zero when depth clamping is requested on the pipeline.
    pub zclamp: u8,
}

impl FfVsKey {
    /// Returns `true` if the generated vertex shader reads the `FfConst` UBO.
    #[must_use]
    pub const fn needs_ubo(&self) -> bool {
        if self.lighting != 0
            || self.blend != 0
            || self.points != 0
            || self.fog_src == FOG_SRC_PLANAR
            || self.fog_src == FOG_SRC_RADIAL
        {
            return true;
        }
        let mut s = 0;
        while s < FF_STAGES {
            if self.texgen[s] != 0 || self.texxform[s] != 0 {
                return true;
            }
            s += 1;
        }
        false
    }
}

/// One texture-combiner stage of a D3D8 fixed-function pixel shader key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FfStage {
    /// Color operation (`TOP_*`).
    pub colorop: u32,
    /// Color argument 0 (`TA_*`).
    pub colorarg0: u32,
    /// Color argument 1 (`TA_*`).
    pub colorarg1: u32,
    /// Color argument 2 (`TA_*`).
    pub colorarg2: u32,
    /// Alpha operation (`TOP_*`).
    pub alphaop: u32,
    /// Alpha argument 0 (`TA_*`).
    pub alphaarg0: u32,
    /// Alpha argument 1 (`TA_*`).
    pub alphaarg1: u32,
    /// Alpha argument 2 (`TA_*`).
    pub alphaarg2: u32,
    /// Destination register (`TA_CURRENT` or `TA_TEMP`).
    pub resultarg: u32,
    /// Non-zero when a texture is sampled at this stage.
    pub texture: u8,
    /// Texture dimensionality (`2` = 2D, `3` = cube, `4` = volume).
    pub tex_dim: u8,
    /// Non-zero for `D3DTSS_ALPHAKILL` (discard texels with `alpha == 0`).
    pub alpha_kill: u8,
    /// Non-zero when no texture is bound in D3D (`Textures[stage] == NULL`);
    /// ops referencing `TA_TEXTURE` pass `CURRENT` through with scale/bias.
    pub unset: u8,
}

/// D3D8 fixed-function pixel shader pipeline key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FfPsKey {
    /// Per-stage texture-combiner state.
    pub st: [FfStage; FF_STAGES],
    /// Number of active stages up to the first `TOP_DISABLE`.
    pub nstages: u8,
    /// Non-zero when alpha test is enabled.
    pub alpha_test: u8,
    /// Alpha comparison function (`D3DCMP_* - 0x200`, `0..=7`).
    pub alpha_func: u8,
    /// Non-zero to add vertex specular color after the stage cascade.
    pub specular: u8,
    /// Non-zero for flat-shaded vertex color inputs.
    pub flat: u8,
    /// Fog mode: `0` off, `1` vertex fog, `2` EXP, `3` EXP2, `4` LINEAR.
    pub fog: u8,
    /// Non-zero when `POINTSPRITEENABLE` is active on a point list.
    pub point_sprite: u8,
    /// Non-zero when rendering to an 8-bit `B8` target (swizzles `.bgra`).
    pub out_bgra: u8,
    /// Non-zero for W-buffering (`gl_FragDepth = wDepth`).
    pub wbuf: u8,
    /// Signed blend emulation: `0` off, `1` `ADDSIGNED`, `2` `REVSUBTRACTSIGNED`.
    pub sblend: u8,
    /// Bitmask of stages sampling the color target (`uFb`) plus `FB_ZEQ*` bits.
    pub fbfetch: u8,
    /// Non-zero for 2D draws at resolution scale `> 1` (enables `unsnap`/`snap2d`).
    pub two_d: u8,
}

/// Paired D3D8 fixed-function vertex and pixel shader keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FfKey {
    /// Vertex stage key.
    pub vs: FfVsKey,
    /// Pixel stage key.
    pub ps: FfPsKey,
}

fn mat_src(k: &FfVsKey, slot: usize, m: u32) -> String {
    let s = if k.colorvertex != 0 { k.src[slot] } else { 0 };
    if s == 1 && (k.fvf & FVF_DIFFUSE) != 0 {
        return "iDiffuse".to_owned();
    }
    if s == 2 && (k.fvf & FVF_SPECULAR) != 0 {
        return "iSpecular".to_owned();
    }
    format!("f[{}]", FFU_MATERIAL + m)
}

/// Generates GLSL 4.50 source for a D3D8 fixed-function vertex shader.
#[must_use]
pub fn ff_gen_vs(k: &FfVsKey, opts: ShaderGenOpts) -> String {
    let mut out = String::with_capacity(4096);
    let pos = k.fvf & FVF_POSITION_MASK;
    let ntc = (k.fvf & FVF_TEXCOUNT_MASK) >> FVF_TEXCOUNT_SHIFT;
    let interp = if k.flat != 0 { "flat " } else { "" };
    let ubo = k.needs_ubo() && (pos != FVF_XYZRHW || k.points != 0);
    let xf = ubo && pos != FVF_XYZRHW;
    let normal = (k.fvf & FVF_NORMAL) != 0;

    let _ = write!(out, "#version 450\n{}", push_glsl(opts.push_ssbo));
    if ubo {
        let _ = writeln!(
            out,
            "layout(set = 1, binding = 0, std140) uniform FfConst {{ vec4 f[{FFU_COUNT}]; }};"
        );
    }
    out.push_str("layout(location = 0) in vec4 iPos;\n");
    if normal {
        let _ = writeln!(
            out,
            "layout(location = 1) in {};",
            if k.cmp_normal != 0 { "uvec2 iNormalP" } else { "vec3 iNormal" }
        );
    }
    if (k.fvf & FVF_DIFFUSE) != 0 {
        out.push_str("layout(location = 2) in vec4 iDiffuse;\n");
    }
    if (k.fvf & FVF_SPECULAR) != 0 {
        out.push_str("layout(location = 3) in vec4 iSpecular;\n");
    }
    for i in 0..ntc.min(FF_STAGES as u32) {
        let _ = writeln!(out, "layout(location = {}) in vec4 iTex{i};", 4 + i);
    }
    if xf && k.blend != 0 {
        out.push_str("layout(location = 8) in vec4 iWeight;\n");
    }
    if k.points != 0 && (k.fvf & FVF_PSIZE) != 0 {
        out.push_str("layout(location = 9) in float iPSize;\n");
    }
    let _ = writeln!(out, "layout(location = 0) {interp}out vec4 vDiffuse;");
    let _ = writeln!(out, "layout(location = 1) {interp}out vec4 vSpecular;");
    for s in 0..u32::from(k.ntex).min(FF_STAGES as u32) {
        let _ = writeln!(out, "layout(location = {}) out vec4 vTex{s};", 2 + s);
    }
    out.push_str("layout(location = 6) out float vFog;\n");
    out.push_str(SNAP_OUT_GLSL);
    if k.wbuf != 0 {
        out.push_str("layout(location = 9) out float vW;\n");
    }
    if xf {
        out.push_str("mat4 m4(int i) { return mat4(f[i], f[i + 1], f[i + 2], f[i + 3]); }\n");
    }
    out.push_str("void main() {\n  vSnap = vec2(0.0);\n  vKey = vec3(0.0);\n");

    if normal && k.cmp_normal != 0 {
        out.push_str(
            "  int nP = int(iNormalP.x | (iNormalP.y << 16u));\n\
             \x20 vec3 iNormal = vec3(bitfieldExtract(nP, 0, 11), bitfieldExtract(nP, 11, 11),\n\
             \x20                     bitfieldExtract(nP, 22, 10)) / vec3(1023.0, 1023.0, 511.0);\n",
        );
    }

    if pos == FVF_XYZRHW {
        out.push_str(
            "  float w = (iPos.w != 0.0) ? 1.0 / iPos.w : 1.0;\n\
             \x20 vec2 scr = iPos.xy * pc.scr.xy + pc.scr.zw;\n",
        );
        out.push_str(&subpixel_glsl("scr", "w"));
        out.push_str(&aa_corner_glsl("scr"));
        out.push_str(&texel_edge_glsl("scr"));
        out.push_str(
            "  vec2 ndc = scr * pc.vp + vec2(-1.0, 1.0);\n\
             \x20 gl_Position = vec4(ndc * w, iPos.z * w, w);\n\
             \x20 vec3 ePos = vec3(0.0), eN = vec3(0.0, 0.0, -1.0);\n",
        );
    } else if !xf {
        out.push_str(
            "  gl_Position = pc.mvp * vec4(iPos.xyz, 1.0);\n\
             \x20 vec3 ePos = vec3(0.0, 0.0, gl_Position.w), eN = vec3(0.0, 0.0, -1.0);\n",
        );
    } else {
        out.push_str("  vec4 p = vec4(iPos.xyz, 1.0);\n");
        let _ =
            writeln!(out, "  vec3 n = {};", if normal { "iNormal" } else { "vec3(0.0, 0.0, 1.0)" });
        if k.blend != 0 {
            out.push_str("  float wl = 1.0;\n  vec4 eP4 = vec4(0.0);\n  vec3 en = vec3(0.0);\n");
            let count = u32::from(k.blend).min(4);
            for i in 0..count {
                let slot = if i != 0 { FFU_BLEND + 4 * (i - 1) } else { FFU_WV };
                if k.blend_mix != 0 && i == u32::from(k.blend) - 1 {
                    let _ = writeln!(
                        out,
                        "  eP4 += wl * (m4({slot}) * p); en += wl * mat3(m4({slot})) * n;"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "  {{ float wi = iWeight[{i}]; wl -= wi;\n\
                         \x20   eP4 += wi * (m4({slot}) * p); en += wi * mat3(m4({slot})) * n; }}"
                    );
                }
            }
            out.push_str("  vec3 ePos = eP4.xyz;\n  vec3 eN = en;\n");
        } else {
            let _ = writeln!(
                out,
                "  vec3 ePos = (m4({FFU_WV}) * p).xyz;\n\
                 \x20 vec3 eN = mat3(f[{n0}].xyz, f[{n1}].xyz, f[{n2}].xyz) * n;",
                n0 = FFU_NORMAL,
                n1 = FFU_NORMAL + 1,
                n2 = FFU_NORMAL + 2
            );
        }
        if k.normalize != 0 {
            out.push_str("  eN = normalize(eN);\n");
        }
        let _ = writeln!(out, "  gl_Position = m4({FFU_PROJ}) * vec4(ePos, 1.0);");
    }

    if k.points != 0 {
        let p = FFU_POINT;
        let _ = writeln!(
            out,
            "  {{ float ps = {};",
            if (k.fvf & FVF_PSIZE) != 0 { "iPSize" } else { "f[104].x" }
        );
        if k.points == 2 && xf {
            let _ = writeln!(
                out,
                "    float d = length(ePos);\n\
                 \x20   ps *= f[{p}].w * inversesqrt(max(f[{p1}].x + f[{p1}].y * d + f[{p1}].z * d * d, 1e-12));",
                p1 = p + 1
            );
        }
        let _ = writeln!(
            out,
            "    gl_PointSize = clamp(ps, f[{p}].y, f[{p}].z) * f[{p1}].w *\n\
             \x20                  float(max((pc.flags >> 16) & 255u, 1u)); }}",
            p1 = p + 1
        );
    }

    if xf && k.lighting != 0 {
        let cd = mat_src(k, 0, 0);
        let ca = mat_src(k, 1, 1);
        let cs = mat_src(k, 2, 2);
        let ce = mat_src(k, 3, 3);
        let _ = writeln!(
            out,
            "  vec3 E = {};",
            if k.local_viewer != 0 { "normalize(-ePos)" } else { "vec3(0.0, 0.0, -1.0)" }
        );
        out.push_str("  vec3 dsum = vec3(0.0), ssum = vec3(0.0), asum = vec3(0.0);\n");
        let nlights = usize::from(k.nlights).min(FF_LIGHTS);
        for i in 0..nlights {
            let l = FFU_LIGHTS + FFU_LIGHT_VEC4 * (i as u32);
            let _ = writeln!(out, "  {{ /* light {i} */");
            if k.light_type[i] == LIGHT_DIRECTIONAL {
                let _ = writeln!(
                    out,
                    "    vec3 l = normalize(-f[{}].xyz);\n    float att = 1.0;",
                    l + 4
                );
            } else {
                let _ = writeln!(
                    out,
                    "    vec3 d = f[{l3}].xyz - ePos;\n    float dist = length(d);\n\
                     \x20   vec3 l = d / max(dist, 1e-6);\n\
                     \x20   float att = dist > f[{l5}].x ? 0.0 :\n\
                     \x20     1.0 / max(f[{l5}].z + f[{l5}].w * dist + f[{l6}].x * dist * dist, 1e-6);",
                    l3 = l + 3,
                    l5 = l + 5,
                    l6 = l + 6
                );
                if k.light_type[i] == LIGHT_SPOT {
                    let _ = writeln!(
                        out,
                        "    float rho = dot(-l, normalize(f[{l4}].xyz));\n\
                         \x20   float ct = f[{l6}].y, cp = f[{l6}].z;\n\
                         \x20   att *= rho > ct ? 1.0 : rho <= cp ? 0.0 :\n\
                         \x20     pow(clamp((rho - cp) / max(ct - cp, 1e-6), 0.0, 1.0), f[{l5}].y);",
                        l4 = l + 4,
                        l5 = l + 5,
                        l6 = l + 6
                    );
                }
            }
            let _ = writeln!(
                out,
                "    float nl = {};\n\
                 \x20   asum += f[{l2}].rgb * att;\n\
                 \x20   dsum += f[{l}].rgb * nl * att;",
                if normal { "max(dot(eN, l), 0.0)" } else { "0.0" },
                l2 = l + 2
            );
            if k.specular != 0 {
                let _ = writeln!(
                    out,
                    "    if (nl > 0.0) {{\n\
                     \x20     float nh = max(dot(eN, normalize(l + E)), 0.0);\n\
                     \x20     ssum += f[{l1}].rgb * pow(nh, f[{mp}].x) * att;\n    }}",
                    l1 = l + 1,
                    mp = FFU_MATERIAL + 4
                );
            }
            out.push_str("  }\n");
        }
        let _ = writeln!(
            out,
            "  vDiffuse = clamp(vec4({ce}.rgb + f[{FFU_AMBIENT}].rgb * {ca}.rgb + asum * {ca}.rgb + dsum * {cd}.rgb, {cd}.a), 0.0, 1.0);"
        );
        if k.specular != 0 {
            let _ = writeln!(out, "  vSpecular = clamp(vec4(ssum * {cs}.rgb, {cs}.a), 0.0, 1.0);");
        } else {
            out.push_str("  vSpecular = vec4(0.0);\n");
        }
    } else {
        let _ = writeln!(
            out,
            "  vDiffuse = {};",
            if (k.fvf & FVF_DIFFUSE) != 0 { "iDiffuse" } else { "vec4(1.0)" }
        );
        let _ = writeln!(
            out,
            "  vSpecular = {};",
            if (k.fvf & FVF_SPECULAR) != 0 { "iSpecular" } else { "vec4(0.0)" }
        );
    }

    let spec_a = if (k.fvf & FVF_SPECULAR) != 0 { "iSpecular.a" } else { "1.0" };
    let fog = if k.fog_src == FOG_SRC_SPEC_ALPHA {
        spec_a
    } else if pos == FVF_XYZRHW {
        if k.fog_src != 0 { "w" } else { spec_a }
    } else if k.fog_src == FOG_SRC_RADIAL && xf {
        "length(ePos)"
    } else {
        "abs(ePos.z)"
    };
    let _ = writeln!(out, "  vFog = {fog};");

    let ntex = usize::from(k.ntex).min(FF_STAGES);
    for s in 0..ntex {
        let src = u32::from(k.texcoord[s] & 7);
        let g = if xf { k.texgen[s] } else { 0 };
        out.push_str("  { vec4 t = ");
        if g == TCI_CAMERANORMAL {
            out.push_str("vec4(eN, 1.0)");
        } else if g == TCI_CAMERAPOSITION {
            out.push_str("vec4(ePos, 1.0)");
        } else if g == TCI_CAMERAREFLECTION {
            out.push_str("vec4(reflect(normalize(ePos), normalize(eN)), 1.0)");
        } else if g == TCI_SPHEREMAP {
            out.push_str(
                "vec4(0.0, 0.0, 0.0, 1.0); { vec3 r = reflect(normalize(ePos), normalize(eN));\n\
                 \x20   float m = 2.0 * sqrt(r.x * r.x + r.y * r.y + (r.z + 1.0) * (r.z + 1.0));\n\
                 \x20   t.xy = r.xy / max(m, 1e-6) + 0.5; }",
            );
        } else if src < ntc {
            match fvf_tex_size(k.fvf, src) {
                1 => {
                    let _ = write!(out, "vec4(iTex{src}.x, 0.0, 0.0, 1.0)");
                }
                2 => {
                    let _ = write!(out, "vec4(iTex{src}.xy, 0.0, 1.0)");
                }
                3 => {
                    let _ = write!(out, "vec4(iTex{src}.xyz, 1.0)");
                }
                _ => {
                    let _ = write!(out, "iTex{src}");
                }
            }
        } else {
            out.push_str("vec4(0.0, 0.0, 0.0, 1.0)");
        }
        out.push_str(";\n");

        let tx = if xf { k.texxform[s] } else { 0 };
        if (tx & 0xF) != 0 {
            let _ = writeln!(out, "    t = m4({}) * t;", FFU_TEXMAT + 4 * (s as u32));
            let cnt = tx & 0xF;
            if (tx & 0x10) != 0 {
                const LAST: [char; 5] = ['w', 'x', 'y', 'z', 'w'];
                let ch = LAST[usize::from(cnt).min(4)];
                let _ = writeln!(out, "    t = vec4(t.xyz, t.{ch});");
            } else if cnt < 4 {
                out.push_str("    t.w = 1.0;\n");
            }
        }
        let _ = writeln!(out, "    vTex{s} = t; }}");
    }

    if pos != FVF_XYZRHW {
        out.push_str(
            "  { vec4 c = gl_Position;\n\
             \x20   vec2 s = c.xy * pc.scr.xy + pc.scr.zw * c.w;\n\
             \x20   if (abs(c.w) > 1e-20) { vec2 q = s / c.w;\n",
        );
        out.push_str(&subpixel_glsl("q", "c.w"));
        out.push_str(&aa_corner_glsl("q"));
        out.push_str(&texel_edge_glsl("q"));
        out.push_str(
            "      s = q * c.w; }\n\
             \x20   gl_Position = vec4(s * pc.vp + vec2(-1.0, 1.0) * c.w, c.z, c.w); }\n",
        );
    }

    if k.zclamp != 0 && opts.zclamp {
        out.push_str(ZCLAMP_GLSL);
    }
    if opts.zw_nudge {
        out.push_str(ZW_NUDGE_GLSL);
    }
    if k.wbuf != 0 {
        out.push_str("  vW = gl_Position.w;\n");
    }
    out.push_str("}\n");
    out
}

// ---- D3D8 fixed-function pixel shader generator ----

fn write_arg(out: &mut String, s: usize, a: u32) {
    let base = match a & TA_SELECTMASK {
        TA_DIFFUSE => "vDiffuse".to_owned(),
        TA_CURRENT => {
            if s != 0 {
                "cur".to_owned()
            } else {
                "vDiffuse".to_owned()
            }
        }
        TA_TEXTURE => format!("t{s}"),
        TA_TFACTOR => "unpackUnorm4x8(pc.tfactor).zyxw".to_owned(),
        TA_SPECULAR => "vSpecular".to_owned(),
        TA_TEMP => "tmp".to_owned(),
        _ => "vec4(0.0)".to_owned(),
    };
    let val = if (a & TA_ALPHAREPLICATE) != 0 { format!("vec4({base}.a)") } else { base };
    if (a & TA_COMPLEMENT) != 0 {
        let _ = write!(out, "(vec4(1.0) - {val})");
    } else {
        out.push_str(&val);
    }
}

fn write_op(out: &mut String, s: usize, o: u32, a0: u32, a1: u32, a2: u32) {
    match o {
        TOP_SELECTARG1 => write_arg(out, s, a1),
        TOP_SELECTARG2 => write_arg(out, s, a2),
        TOP_MODULATE => {
            out.push('(');
            write_arg(out, s, a1);
            out.push_str(" * ");
            write_arg(out, s, a2);
            out.push(')');
        }
        TOP_MODULATE2X => {
            out.push_str("(2.0 * ");
            write_arg(out, s, a1);
            out.push_str(" * ");
            write_arg(out, s, a2);
            out.push(')');
        }
        TOP_MODULATE4X => {
            out.push_str("(4.0 * ");
            write_arg(out, s, a1);
            out.push_str(" * ");
            write_arg(out, s, a2);
            out.push(')');
        }
        TOP_ADD => {
            out.push('(');
            write_arg(out, s, a1);
            out.push_str(" + ");
            write_arg(out, s, a2);
            out.push(')');
        }
        TOP_ADDSIGNED => {
            out.push('(');
            write_arg(out, s, a1);
            out.push_str(" + ");
            write_arg(out, s, a2);
            out.push_str(" - 0.5)");
        }
        TOP_ADDSIGNED2X => {
            out.push_str("(2.0 * (");
            write_arg(out, s, a1);
            out.push_str(" + ");
            write_arg(out, s, a2);
            out.push_str(" - 0.5))");
        }
        TOP_SUBTRACT => {
            out.push('(');
            write_arg(out, s, a1);
            out.push_str(" - ");
            write_arg(out, s, a2);
            out.push(')');
        }
        TOP_ADDSMOOTH => {
            out.push('(');
            write_arg(out, s, a1);
            out.push_str(" + ");
            write_arg(out, s, a2);
            out.push_str(" * (vec4(1.0) - ");
            write_arg(out, s, a1);
            out.push_str("))");
        }
        TOP_BLENDDIFFUSEALPHA => {
            out.push_str("mix(");
            write_arg(out, s, a2);
            out.push_str(", ");
            write_arg(out, s, a1);
            out.push_str(", vDiffuse.a)");
        }
        TOP_BLENDCURRENTALPHA => {
            out.push_str("mix(");
            write_arg(out, s, a2);
            out.push_str(", ");
            write_arg(out, s, a1);
            let _ = write!(out, ", {}.a)", if s != 0 { "cur" } else { "vDiffuse" });
        }
        TOP_BLENDTEXTUREALPHA => {
            out.push_str("mix(");
            write_arg(out, s, a2);
            out.push_str(", ");
            write_arg(out, s, a1);
            let _ = write!(out, ", t{s}.a)");
        }
        TOP_BLENDFACTORALPHA => {
            out.push_str("mix(");
            write_arg(out, s, a2);
            out.push_str(", ");
            write_arg(out, s, a1);
            out.push_str(", unpackUnorm4x8(pc.tfactor).w)");
        }
        TOP_BLENDTEXTUREALPHAPM => {
            out.push('(');
            write_arg(out, s, a1);
            out.push_str(" + ");
            write_arg(out, s, a2);
            let _ = write!(out, " * (1.0 - t{s}.a))");
        }
        TOP_PREMODULATE => write_arg(out, s, a1),
        TOP_MODULATEALPHA_ADDCOLOR => {
            out.push('(');
            write_arg(out, s, a1);
            out.push_str(" + ");
            write_arg(out, s, a1);
            out.push_str(".a * ");
            write_arg(out, s, a2);
            out.push(')');
        }
        TOP_MODULATECOLOR_ADDALPHA => {
            out.push('(');
            write_arg(out, s, a1);
            out.push_str(" * ");
            write_arg(out, s, a2);
            out.push_str(" + ");
            write_arg(out, s, a1);
            out.push_str(".a)");
        }
        TOP_MODULATEINVALPHA_ADDCOLOR => {
            out.push('(');
            write_arg(out, s, a1);
            out.push_str(" + (1.0 - ");
            write_arg(out, s, a1);
            out.push_str(".a) * ");
            write_arg(out, s, a2);
            out.push(')');
        }
        TOP_MODULATEINVCOLOR_ADDALPHA => {
            out.push_str("((vec4(1.0) - ");
            write_arg(out, s, a1);
            out.push_str(") * ");
            write_arg(out, s, a2);
            out.push_str(" + ");
            write_arg(out, s, a1);
            out.push_str(".a)");
        }
        TOP_DOTPRODUCT3 => {
            out.push_str("vec4(clamp(4.0 * dot((");
            write_arg(out, s, a1);
            out.push_str(").rgb - 0.5, (");
            write_arg(out, s, a2);
            out.push_str(").rgb - 0.5), 0.0, 1.0))");
        }
        TOP_MULTIPLYADD => {
            out.push('(');
            write_arg(out, s, a0);
            out.push_str(" + ");
            write_arg(out, s, a1);
            out.push_str(" * ");
            write_arg(out, s, a2);
            out.push(')');
        }
        TOP_LERP => {
            out.push_str("mix(");
            write_arg(out, s, a2);
            out.push_str(", ");
            write_arg(out, s, a1);
            out.push_str(", ");
            write_arg(out, s, a0);
            out.push(')');
        }
        _ => out.push_str(if s != 0 { "cur" } else { "vDiffuse" }),
    }
}

fn reads_tex(o: u32, a0: u32, a1: u32, a2: u32, first: bool) -> bool {
    let t0 = (a0 & TA_SELECTMASK) == TA_TEXTURE;
    let t1 = (a1 & TA_SELECTMASK) == TA_TEXTURE;
    let t2 = (a2 & TA_SELECTMASK) == TA_TEXTURE;
    match o {
        TOP_DISABLE | TOP_BUMPENVMAP | TOP_BUMPENVMAPLUMINANCE => false,
        TOP_SELECTARG1 => t1,
        TOP_SELECTARG2 => t2,
        TOP_BLENDTEXTUREALPHA | TOP_BLENDTEXTUREALPHAPM => true,
        TOP_PREMODULATE => t1 || first,
        TOP_MULTIPLYADD | TOP_LERP => t0 || t1 || t2,
        _ => t1 || t2,
    }
}

fn write_passthrough(out: &mut String, s: usize, o: u32) {
    let c = if s != 0 { "cur" } else { "vDiffuse" };
    match o {
        TOP_MODULATE2X => {
            let _ = write!(out, "(2.0 * {c})");
        }
        TOP_MODULATE4X => {
            let _ = write!(out, "(4.0 * {c})");
        }
        TOP_ADDSIGNED => {
            let _ = write!(out, "({c} - 0.5)");
        }
        TOP_ADDSIGNED2X => {
            let _ = write!(out, "(2.0 * ({c} - 0.5))");
        }
        _ => out.push_str(c),
    }
}

/// Generates GLSL 4.50 source for a D3D8 fixed-function pixel shader.
#[must_use]
pub fn ff_gen_fs(k: &FfPsKey, opts: ShaderGenOpts) -> String {
    let mut out = String::with_capacity(4096);
    let interp = if k.flat != 0 { "flat " } else { "" };
    let nstages = usize::from(k.nstages).min(FF_STAGES);

    let _ = write!(
        out,
        "#version 450\n#extension GL_EXT_nonuniform_qualifier : require\n{}",
        push_glsl(opts.push_ssbo)
    );
    out.push_str(
        "layout(set = 0, binding = 0) uniform texture2D uTex2D[];\n\
         layout(set = 0, binding = 1) uniform sampler uSmp[];\n",
    );
    let _ = writeln!(out, "layout(location = 0) {interp}in vec4 vDiffuse;");
    let _ = writeln!(out, "layout(location = 1) {interp}in vec4 vSpecular;");
    for (s, stage) in k.st.iter().enumerate().take(nstages) {
        if stage.texture != 0 {
            let _ = writeln!(out, "layout(location = {}) in vec4 vTex{s}i;", 2 + s);
        }
    }
    if k.fog != 0 {
        out.push_str("layout(location = 6) in float vFog;\n");
    }
    if k.wbuf != 0 {
        out.push_str(WBUF_IN_GLSL);
    }
    out.push_str("layout(location = 0) out vec4 oColor;\n");
    out.push_str(NVPROJ_GLSL);
    if k.two_d != 0 {
        out.push_str(UNSNAP_GLSL);
    }
    if k.sblend == 1 || k.sblend == 2 || (k.fbfetch & !FB_ZEQ) != 0 {
        out.push_str(
            "layout(input_attachment_index = 0, set = 2, binding = 0) uniform subpassInput uFb;\n",
        );
    }
    if (k.fbfetch & FB_ZEQ) != 0 {
        out.push_str(ZEQ_DECL_GLSL);
    }

    out.push_str("void main() {\n  vec4 cur = vDiffuse, tmp = vec4(0.0), r;\n");
    for s in 0..nstages {
        if k.st[s].texture != 0 {
            if k.two_d != 0 {
                let _ = writeln!(out, "  vec4 vTex{s} = snap2d({s}u, unsnap(vTex{s}i));");
            } else {
                let _ = writeln!(out, "  vec4 vTex{s} = vTex{s}i;");
            }
        }
    }
    if k.wbuf != 0 {
        out.push_str(WBUF_CALC_GLSL);
    }

    for s in 0..nstages {
        let st = &k.st[s];
        if st.texture != 0 && ((k.fbfetch >> s) & 1) != 0 {
            let _ = writeln!(
                out,
                "  vec4 t{s} = subpassLoad(uFb){};",
                if k.out_bgra != 0 { ".bgra" } else { "" }
            );
            if st.alpha_kill != 0 {
                let _ = writeln!(out, "  if (t{s}.a == 0.0) discard;");
            }
        } else if st.texture != 0 {
            if s == 0 && k.point_sprite != 0 {
                out.push_str("  vec2 uv0 = gl_PointCoord;\n");
            } else {
                let _ = writeln!(
                    out,
                    "  vec2 uv{s} = nvproj(vTex{s}).xy;\n\
                     \x20 if ((pc.flags & {lin_bit}u) != 0u) uv{s} /= vec2(textureSize(sampler2D(\
                     uTex2D[nonuniformEXT(pc.tex[{s}] & 0xFFFFu)], uSmp[0]), 0)) /\n\
                     \x20     ((pc.flags & {scale_bit}u) != 0u ? float(pc.flags >> 24) : 1.0);",
                    lin_bit = 1u32 << s,
                    scale_bit = 256u32 << s
                );
            }
            let _ = writeln!(
                out,
                "  vec4 t{s} = texture(sampler2D(uTex2D[nonuniformEXT(pc.tex[{s}] & 0xFFFFu)], \
                 uSmp[nonuniformEXT((pc.tex[{s}] >> 16) & 0x0FFFu)]), uv{s});"
            );
            if st.alpha_kill != 0 {
                let _ = writeln!(out, "  if (t{s}.a == 0.0) discard;");
            }
        } else {
            let _ = writeln!(out, "  vec4 t{s} = vec4(1.0);");
        }

        out.push_str("  r.rgb = (");
        if st.unset != 0 && reads_tex(st.colorop, st.colorarg0, st.colorarg1, st.colorarg2, s == 0)
        {
            write_passthrough(&mut out, s, st.colorop);
        } else {
            write_op(&mut out, s, st.colorop, st.colorarg0, st.colorarg1, st.colorarg2);
        }
        out.push_str(").rgb;\n  r.a = (");
        if st.alphaop == TOP_DISABLE {
            out.push_str(if s != 0 { "cur" } else { "vDiffuse" });
        } else if st.unset != 0
            && reads_tex(st.alphaop, st.alphaarg0, st.alphaarg1, st.alphaarg2, s == 0)
        {
            write_passthrough(&mut out, s, st.alphaop);
        } else {
            write_op(&mut out, s, st.alphaop, st.alphaarg0, st.alphaarg1, st.alphaarg2);
        }
        out.push_str(").a;\n  r = clamp(r, 0.0, 1.0);\n");
        let _ = writeln!(
            out,
            "  {} = r;",
            if (st.resultarg & TA_SELECTMASK) == TA_TEMP { "tmp" } else { "cur" }
        );
    }

    if k.specular != 0 {
        out.push_str("  cur.rgb = clamp(cur.rgb + vSpecular.rgb, 0.0, 1.0);\n");
    }

    match k.fog {
        0 => {}
        1 => out.push_str("  float fogf = isnan(vFog) ? 1.0 : clamp(vFog, 0.0, 1.0);\n"),
        2 => out.push_str("  float fogf = clamp(exp(-vFog * pc.fog.z), 0.0, 1.0);\n"),
        3 => out.push_str(
            "  float fd = vFog * pc.fog.z;\n\
             \x20 float fogf = clamp(exp(-fd * fd), 0.0, 1.0);\n",
        ),
        _ => out.push_str(
            "  float fogf = clamp((pc.fog.y - vFog) / (pc.fog.y - pc.fog.x), 0.0, 1.0);\n",
        ),
    }
    if k.fog >= 2 && opts.fognan {
        out.push_str("  if (vFog > 1e20) fogf = 1.0;\n");
    }
    if k.fog != 0 {
        out.push_str("  cur.rgb = mix(unpackUnorm4x8(pc.fog_color).zyx, cur.rgb, fogf);\n");
    }

    if k.alpha_test != 0 && k.alpha_func < 8 {
        let cmp = ALPHA_CMP_GLSL[usize::from(k.alpha_func)];
        let _ = writeln!(
            out,
            "  {{ float a = floor(cur.a * 255.0 + 0.5), r = floor(pc.alpha_ref * 255.0 + 0.5);\n\
             \x20   if (!({cmp})) discard; }}"
        );
    }
    if (k.fbfetch & FB_ZEQ) != 0 {
        if k.wbuf != 0 {
            out.push_str(&zeq_wtest_glsl(k.fbfetch));
        } else {
            out.push_str(zeq_test_glsl(k.fbfetch));
        }
    }
    let _ = writeln!(out, "  oColor = {};", if k.out_bgra != 0 { "cur.bgra" } else { "cur" });
    out.push_str(signed_blend_glsl(k.sblend));
    if k.wbuf != 0 {
        out.push_str(WBUF_STORE_GLSL);
    }
    out.push_str("}\n");

    let mut glsl = if opts.fixed_slots { glsl_fixed_slots(&out) } else { out };
    if opts.lod_bias
        && let Some(rewritten) = glsl_lod_bias(&glsl)
    {
        glsl = rewritten;
    }
    glsl
}

// ---- NV2A Kelvin hardware fixed-function vertex stage (ffhw) ----

/// Magic word (`"FHW1"`) identifying an [`FfhwKey`] carried in program token
/// slots (valid NV2A vertex microcode word 0 is always `0`).
pub const FFHW_MAGIC: u32 = 0x3157_4846;

/// Number of 16-byte program slots occupied by a packed [`FfhwKey`] (48 bytes).
pub const FFHW_SLOTS: usize = 3;

/// Hardware texgen mode: disabled.
pub const FFHW_TG_OFF: u8 = 0;
/// Hardware texgen mode: eye-linear plane dot product.
pub const FFHW_TG_EYE: u8 = 1;
/// Hardware texgen mode: object-linear plane dot product.
pub const FFHW_TG_OBJECT: u8 = 2;
/// Hardware texgen mode: sphere map.
pub const FFHW_TG_SPHERE: u8 = 3;
/// Hardware texgen mode: reflection map.
pub const FFHW_TG_REFLECTION: u8 = 4;
/// Hardware texgen mode: normal map.
pub const FFHW_TG_NORMAL: u8 = 5;

/// Hardware FF constant slot: `SET_COMPOSITE_MATRIX` (4 rows).
pub const FFHW_C_COMPOSITE: u32 = 0;
/// Hardware FF constant slot: `SET_MODEL_VIEW_MATRIX` 0..3 (16 rows).
pub const FFHW_C_MODELVIEW: u32 = 4;
/// Hardware FF constant slot: `SET_INVERSE_MODEL_VIEW_MATRIX` 0..3 (16 rows).
pub const FFHW_C_INVMODELVIEW: u32 = 20;
/// Hardware FF constant slot: `SET_TEXTURE_MATRIX` 0..3 (16 rows).
pub const FFHW_C_TEXMAT: u32 = 36;
/// Hardware FF constant slot: `SET_TEXGEN_PLANE_S/T/R/Q` for stages 0..3.
pub const FFHW_C_TEXGEN: u32 = 52;
/// Hardware FF constant slot: `SET_VIEWPORT_OFFSET`.
pub const FFHW_C_VPOFF: u32 = 68;
/// Hardware FF constant slot: `SET_FOG_PLANE`.
pub const FFHW_C_FOGPLANE: u32 = 69;
/// Hardware FF constant slot: `SET_EYE_POSITION`.
pub const FFHW_C_EYE: u32 = 70;
/// Hardware FF constant slot: `SET_SCENE_AMBIENT_COLOR` + `SET_MATERIAL_ALPHA`.
pub const FFHW_C_AMBIENT: u32 = 71;
/// Hardware FF constant slot: `SET_MATERIAL_EMISSION`.
pub const FFHW_C_EMISSION: u32 = 72;
/// Hardware FF constant slot: `(front_spec_pow, back_spec_pow, point_size, _)`.
pub const FFHW_C_PARAMS: u32 = 73;
/// Hardware FF constant slot: `SET_POINT_PARAMS` (2 vec4).
pub const FFHW_C_POINT: u32 = 74;
/// Hardware FF constant slot: per-light block base (`FFHW_LIGHT_VEC4` per light).
pub const FFHW_C_LIGHTS: u32 = 76;
/// Total vec4 slots in the hardware FF constant layout.
pub const FFHW_COUNT: usize = 156;

/// Light sub-slot: ambient color.
pub const FFHW_L_AMBIENT: u32 = 0;
/// Light sub-slot: diffuse color.
pub const FFHW_L_DIFFUSE: u32 = 1;
/// Light sub-slot: specular color.
pub const FFHW_L_SPECULAR: u32 = 2;
/// Light sub-slot: `SET_LIGHT_LOCAL_RANGE` (`x`).
pub const FFHW_L_RANGE: u32 = 3;
/// Light sub-slot: `SET_LIGHT_INFINITE_HALF_VECTOR`.
pub const FFHW_L_HALF: u32 = 4;
/// Light sub-slot: `SET_LIGHT_INFINITE_DIRECTION`.
pub const FFHW_L_DIRECTION: u32 = 5;
/// Light sub-slot: `SET_LIGHT_SPOT_FALLOFF`.
pub const FFHW_L_FALLOFF: u32 = 6;
/// Light sub-slot: `SET_LIGHT_SPOT_DIRECTION`.
pub const FFHW_L_SPOT: u32 = 7;
/// Light sub-slot: `SET_LIGHT_LOCAL_POSITION`.
pub const FFHW_L_POSITION: u32 = 8;
/// Light sub-slot: `SET_LIGHT_LOCAL_ATTENUATION`.
pub const FFHW_L_ATTENUATION: u32 = 9;
/// Number of vec4 slots per hardware light.
pub const FFHW_LIGHT_VEC4: u32 = 10;

/// NV2A Kelvin hardware fixed-function vertex pipeline key (48 bytes = 3
/// vertex-program slots).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FfhwKey {
    /// Magic header word ([`FFHW_MAGIC`]).
    pub magic: u32,
    /// `SET_SKIN_MODE`: `0` off, `1` = 2G, `2` = 2, `3` = 3G, `4` = 3, `5` = 4G,
    /// `6` = 4.
    pub skin: u8,
    /// `SET_LIGHTING_ENABLE`.
    pub lighting: u8,
    /// `SET_NORMALIZATION_ENABLE`.
    pub normalize: u8,
    /// `SET_LIGHT_CONTROL` local-eye bit.
    pub local_eye: u8,
    /// `SET_LIGHT_CONTROL` separate-specular bit.
    pub separate_spec: u8,
    /// `SET_LIGHT_CONTROL` alpha-from-material-specular bit.
    pub alpha_mat_spec: u8,
    /// `SET_SPECULAR_ENABLE`.
    pub specular: u8,
    /// `0` off, otherwise `SET_FOG_GEN_MODE + 1`.
    pub fog: u8,
    /// `SET_COLOR_MATERIAL` sources for `[emission, ambient, diffuse, specular]`:
    /// `0` material, `1` diffuse (`v3`), `2` specular (`v4`).
    pub src: [u8; 4],
    /// `SET_LIGHT_ENABLE_MASK` per light: `0` off, `1` infinite, `2` local,
    /// `3` spot.
    pub light: [u8; 8],
    /// Per-stage, per-coordinate `(S, T, R, Q)` texgen mode (`FFHW_TG_*`).
    pub texgen: [[u8; 4]; 4],
    /// `SET_TEXTURE_MATRIX_ENABLE` bitmask (one bit per stage).
    pub texmat: u8,
    /// `SET_POINT_PARAMS_ENABLE`.
    pub points: u8,
}

impl Default for FfhwKey {
    fn default() -> Self {
        Self {
            magic: FFHW_MAGIC,
            skin: 0,
            lighting: 0,
            normalize: 0,
            local_eye: 0,
            separate_spec: 0,
            alpha_mat_spec: 0,
            specular: 0,
            fog: 0,
            src: [0; 4],
            light: [0; 8],
            texgen: [[0; 4]; 4],
            texmat: 0,
            points: 0,
        }
    }
}

impl FfhwKey {
    /// Serializes the key into its exact 48-byte (`3 x [u32; 4]`) token layout
    /// expected by the hardware FF vertex shader and uber FF interpreter.
    #[must_use]
    #[expect(
        clippy::wrong_self_convention,
        reason = "large Copy struct passed by reference to avoid stack copy"
    )]
    pub fn to_tokens(&self) -> [[u32; 4]; FFHW_SLOTS] {
        let mut bytes = [0u8; 48];
        bytes[0..4].copy_from_slice(&self.magic.to_le_bytes());
        bytes[4] = self.skin;
        bytes[5] = self.lighting;
        bytes[6] = self.normalize;
        bytes[7] = self.local_eye;
        bytes[8] = self.separate_spec;
        bytes[9] = self.alpha_mat_spec;
        bytes[10] = self.specular;
        bytes[11] = self.fog;
        bytes[12..16].copy_from_slice(&self.src);
        bytes[16..24].copy_from_slice(&self.light);
        for s in 0..4 {
            bytes[24 + 4 * s..24 + 4 * s + 4].copy_from_slice(&self.texgen[s]);
        }
        bytes[40] = self.texmat;
        bytes[41] = self.points;

        let mut tokens = [[0u32; 4]; FFHW_SLOTS];
        let (slot_chunks, _) = bytes.as_chunks::<16>();
        for (slot, chunk) in tokens.iter_mut().zip(slot_chunks) {
            let (word_chunks, _) = chunk.as_chunks::<4>();
            for (word, &wbytes) in slot.iter_mut().zip(word_chunks) {
                *word = u32::from_le_bytes(wbytes);
            }
        }
        tokens
    }

    /// Decodes an [`FfhwKey`] from program token slots if they start with
    /// [`FFHW_MAGIC`].
    #[must_use]
    pub fn from_tokens(tokens: &[[u32; 4]]) -> Option<Self> {
        if !ffhw_is(tokens) {
            return None;
        }
        let mut bytes = [0u8; 48];
        for (slot_idx, slot) in tokens[..FFHW_SLOTS].iter().enumerate() {
            for (w_idx, &word) in slot.iter().enumerate() {
                let off = slot_idx * 16 + w_idx * 4;
                bytes[off..off + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        let mut texgen = [[0u8; 4]; 4];
        for s in 0..4 {
            texgen[s].copy_from_slice(&bytes[24 + 4 * s..24 + 4 * s + 4]);
        }
        let mut src = [0u8; 4];
        src.copy_from_slice(&bytes[12..16]);
        let mut light = [0u8; 8];
        light.copy_from_slice(&bytes[16..24]);

        Some(Self {
            magic: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            skin: bytes[4],
            lighting: bytes[5],
            normalize: bytes[6],
            local_eye: bytes[7],
            separate_spec: bytes[8],
            alpha_mat_spec: bytes[9],
            specular: bytes[10],
            fog: bytes[11],
            src,
            light,
            texgen,
            texmat: bytes[40],
            points: bytes[41],
        })
    }
}

/// Returns `true` if `tokens` holds a packed [`FfhwKey`].
#[inline]
#[must_use]
pub fn ffhw_is(tokens: &[[u32; 4]]) -> bool {
    tokens.len() >= FFHW_SLOTS && tokens[0][0] == FFHW_MAGIC
}

fn ffhw_src_rgb(s: u8) -> &'static str {
    match s {
        1 => "v3.rgb",
        2 => "v4.rgb",
        _ => "vec3(1.0)",
    }
}

fn ffhw_emit_skinning(out: &mut String, k: &FfhwKey) {
    const SKIN: [(u32, bool); 7] =
        [(0, false), (2, true), (2, false), (3, true), (3, false), (4, true), (4, false)];
    let (n, mix) =
        if usize::from(k.skin) < SKIN.len() { SKIN[usize::from(k.skin)] } else { (0, false) };
    if n == 0 {
        let _ = writeln!(
            out,
            "    tPos = XF(pos, {FFHW_C_MODELVIEW});\n\
             \x20   tN = XF(n4, {FFHW_C_INVMODELVIEW}).xyz;"
        );
        return;
    }
    out.push_str(
        "    tPos = vec4(0.0);\n\
         \x20   tN = vec3(0.0);\n\
         \x20   float wn = 1.0, wi;\n",
    );
    const COMPS: [char; 4] = ['x', 'y', 'z', 'w'];
    for i in 0..n {
        if mix && i == n - 1 {
            out.push_str("    wi = wn;\n");
        } else {
            let _ = writeln!(out, "    wi = v1.{};", COMPS[i as usize]);
            if mix {
                out.push_str("    wn -= wi;\n");
            }
        }
        let _ = writeln!(
            out,
            "    tPos += XF(pos, {mv}) * wi;\n\
             \x20   tN += XF(n4, {imv}).xyz * wi;",
            mv = FFHW_C_MODELVIEW + 4 * i,
            imv = FFHW_C_INVMODELVIEW + 4 * i
        );
    }
}

fn ffhw_emit_texgen(out: &mut String, k: &FfhwKey) {
    const COMPS: [char; 4] = ['x', 'y', 'z', 'w'];
    for s in 0..4u32 {
        let _ = writeln!(out, "    oT{s} = v{};", 9 + s);
        for j in 0..4u32 {
            let g = k.texgen[s as usize][j as usize];
            let plane = FFHW_C_TEXGEN + 4 * s + j;
            let c = COMPS[j as usize];
            if g == FFHW_TG_EYE {
                let _ = writeln!(out, "    oT{s}.{c} = dot(c[{plane}], tPos);");
            } else if g == FFHW_TG_OBJECT {
                let _ = writeln!(out, "    oT{s}.{c} = dot(c[{plane}], pos);");
            } else if g == FFHW_TG_SPHERE && j < 2 {
                let _ = writeln!(
                    out,
                    "    {{ vec3 r = reflect(normalize(tPos.xyz), tN);\n\
                     \x20     oT{s}.{c} = r.{c} / (2.0 * length(r + vec3(0.0, 0.0, 1.0))) + 0.5; }}"
                );
            } else if g == FFHW_TG_REFLECTION && j < 3 {
                let _ = writeln!(out, "    oT{s}.{c} = reflect(normalize(tPos.xyz), tN).{c};");
            } else if g == FFHW_TG_NORMAL && j < 3 {
                let _ = writeln!(out, "    oT{s}.{c} = tN.{c};");
            }
        }
        if (k.texmat & (1u8 << s)) != 0 {
            let _ = writeln!(out, "    oT{s} = XF(oT{s}, {});", FFHW_C_TEXMAT + 4 * s);
        }
    }
}

fn ffhw_emit_lighting(out: &mut String, k: &FfhwKey) {
    if k.lighting == 0 {
        out.push_str("    oD0 = v3;\n    oD1 = v4;\n");
        return;
    }
    let alpha = match k.src[2] {
        1 => "v3.a".to_owned(),
        2 => "v4.a".to_owned(),
        _ => format!("c[{FFHW_C_AMBIENT}].w"),
    };
    let amb = format!("c[{FFHW_C_AMBIENT}].rgb");
    let s1 = if k.src[1] == 0 { amb.as_str() } else { ffhw_src_rgb(k.src[1]) };
    let s0 = if k.src[0] == 0 { amb.as_str() } else { ffhw_src_rgb(k.src[0]) };
    let _ = writeln!(
        out,
        "    oD0 = vec4({s1} * c[{FFHW_C_EMISSION}].rgb + {s0}, {alpha});\n\
         \x20   oD1 = vec4(0.0, 0.0, 0.0, v4.a);"
    );
    if k.local_eye != 0 {
        let _ = writeln!(
            out,
            "    vec3 eyeV = normalize(c[{FFHW_C_EYE}].xyz / c[{FFHW_C_EYE}].w - tPos.xyz / tPos.w);"
        );
    } else {
        out.push_str("    vec3 eyeV = vec3(0.0, 0.0, -1.0);\n");
    }

    for i in 0..8u32 {
        let t = k.light[i as usize];
        if t == 0 {
            continue;
        }
        let l = FFHW_C_LIGHTS + FFHW_LIGHT_VEC4 * i;
        let _ = writeln!(
            out,
            "    {{ /* light {i} */\n\
             \x20     float att = 1.0, nl, nh;\n\
             \x20     bool lit = true;"
        );
        if t == 1 {
            let _ = writeln!(
                out,
                "      vec3 Ld = normalize(c[{dir}].xyz);\n\
                 \x20     nl = max(dot(tN, Ld), 0.0);",
                dir = l + FFHW_L_DIRECTION
            );
            if k.local_eye != 0 {
                out.push_str("      nh = max(dot(tN, normalize(Ld + eyeV)), 0.0);\n");
            } else {
                let _ = writeln!(
                    out,
                    "      nh = max(dot(tN, c[{half}].xyz), 0.0);",
                    half = l + FFHW_L_HALF
                );
            }
        } else {
            let _ = writeln!(
                out,
                "      vec3 VP = c[{pos}].xyz - tPos.xyz / tPos.w;\n\
                 \x20     float d = length(VP);\n\
                 \x20     lit = d <= c[{rng}].x;\n\
                 \x20     VP = normalize(VP);\n\
                 \x20     vec3 at = c[{att}].xyz;\n\
                 \x20     att = 1.0 / (at.x + at.y * d + at.z * d * d);\n\
                 \x20     nl = max(dot(tN, VP), 0.0);\n\
                 \x20     nh = max(dot(tN, normalize(VP + eyeV)), 0.0);",
                pos = l + FFHW_L_POSITION,
                rng = l + FFHW_L_RANGE,
                att = l + FFHW_L_ATTENUATION
            );
            if t == 3 {
                let _ = writeln!(
                    out,
                    "      vec4 sd = c[{spot}];\n\
                     \x20     float inv = 1.0 / length(sd.xyz), cphi = -inv * sd.w;\n\
                     \x20     float sdv = dot(sd.xyz, VP), rho = inv * sdv;\n\
                     \x20     if (rho <= cphi) att = 0.0;\n\
                     \x20     else if (rho <= inv + cphi) att *= sdv + sd.w;",
                    spot = l + FFHW_L_SPOT
                );
            }
        }
        let _ = writeln!(
            out,
            "      if (lit) {{\n\
             \x20       float pf = nl == 0.0 || nh == 0.0 ? 0.0 : pow(nh, c[{FFHW_C_PARAMS}].x);\n\
             \x20       oD0.rgb += c[{la}].rgb * att;\n\
             \x20       oD0.rgb += {s2} * c[{ld}].rgb * (att * nl);\n\
             \x20       oD1.rgb += {s3} * c[{ls}].rgb * (att * pf);\n\
             \x20     }}\n\
             \x20   }}",
            la = l + FFHW_L_AMBIENT,
            s2 = ffhw_src_rgb(k.src[2]),
            ld = l + FFHW_L_DIFFUSE,
            s3 = ffhw_src_rgb(k.src[3]),
            ls = l + FFHW_L_SPECULAR
        );
    }
}

/// Generates GLSL 4.50 source for an NV2A Kelvin hardware fixed-function vertex
/// shader directly from `key` and vertex-interface key `vk`, with explicit
/// point-list sizing control `points`.
#[must_use]
pub fn ffhw_gen_vs_from_key_pts(
    k: &FfhwKey,
    vk: &VshKey,
    points: bool,
    opts: ShaderGenOpts,
) -> String {
    let mut body = String::with_capacity(4096);
    body.push_str(
        "#define XF(v, b) vec4(dot((v), c[(b)]), dot((v), c[(b) + 1]), \
         dot((v), c[(b) + 2]), dot((v), c[(b) + 3]))\n\
         #define XFN(v, b) vec4(nvdot((v), c[(b)]), nvdot((v), c[(b) + 1]), \
         nvdot((v), c[(b) + 2]), nvdot((v), c[(b) + 3]))\n\
         \x20 {\n\
         \x20   vec4 pos = v0, n4 = vec4(v2.xyz, 0.0), tPos;\n\
         \x20   vec3 tN;\n",
    );
    ffhw_emit_skinning(&mut body, k);
    if k.normalize != 0 {
        body.push_str("    tN = normalize(tN);\n");
    }
    ffhw_emit_texgen(&mut body, k);
    ffhw_emit_lighting(&mut body, k);
    body.push_str("    oB0 = v7;\n    oB1 = v8;\n");
    if k.specular == 0 {
        body.push_str("    oD1 = vec4(0.0, 0.0, 0.0, 1.0);\n    oB1 = vec4(0.0, 0.0, 0.0, 1.0);\n");
    } else {
        if k.separate_spec == 0 {
            if k.lighting != 0 {
                body.push_str("    oD0.rgb += oD1.rgb;\n");
            }
            body.push_str("    oD1 = v4;\n");
        }
        if k.alpha_mat_spec == 0 {
            body.push_str("    oD1.a = 1.0;\n    oB1.a = 1.0;\n");
        }
    }
    if k.fog != 0 {
        let mode = k.fog - 1;
        if matches!(mode, 1..=3) {
            body.push_str(
                "    vec3 fE = tPos.w != 0.0 && tPos.w != 1.0 ? tPos.xyz / tPos.w : tPos.xyz;\n",
            );
        }
        match mode {
            0 => body.push_str("    oFog = vec4(clamp(v4.a, 0.0, 1.0));\n"),
            1 => body.push_str("    oFog = vec4(length(fE));\n"),
            2 => {
                let _ = writeln!(
                    body,
                    "    oFog = vec4(dot(c[{FFHW_C_FOGPLANE}].xyz, fE) + c[{FFHW_C_FOGPLANE}].w);"
                );
            }
            3 => {
                let _ = writeln!(
                    body,
                    "    oFog = vec4(abs(dot(c[{FFHW_C_FOGPLANE}].xyz, fE) + c[{FFHW_C_FOGPLANE}].w));"
                );
            }
            _ => body.push_str("    oFog = vec4(v5.x);\n"),
        }
    }
    if k.points != 0 {
        let p = FFHW_C_POINT;
        let _ = writeln!(
            body,
            "    {{ float de = length(tPos.xyz);\n\
             \x20     float pmin = min(c[{p1}].w, 63.875), pmax = min(c[{p}].w + pmin, 63.875);\n\
             \x20     oPts.x = clamp((inversesqrt(c[{p}].x + c[{p}].y * de + c[{p}].z * de * de) + \
             c[{p1}].z) * c[{p}].w + c[{p1}].w, pmin, pmax); }}",
            p1 = p + 1
        );
    } else {
        let _ = writeln!(body, "    oPts.x = max(c[{FFHW_C_PARAMS}].z, 1.0);");
    }
    // Single-rounded DP4 composite transform and RCC multiply matching vertex
    // programs so multi-pass FF+VSH EQUAL depth tests agree (Pandora Tomorrow).
    let _ = writeln!(
        body,
        "    vec4 sp = XFN({pos_src}, {FFHW_C_COMPOSITE});\n\
         \x20   float aw = clamp(abs(sp.w), 5.421011e-20, 1.8446744e19);\n\
         \x20   float sw = sp.w < 0.0 ? -aw : aw;\n\
         \x20   oPos = vec4((mulz(sp.xyzz, rcc4(sp.w)) + c[{FFHW_C_VPOFF}].xyzz).xyz, sw);\n\
         \x20 }}\n\
         #undef XF\n\
         #undef XFN",
        pos_src = if k.skin != 0 { "tPos" } else { "pos" }
    );

    vsh_gen_wrap_pts(vk, &body, k.fog != 0, points, opts)
}

/// Generates GLSL 4.50 source for an NV2A Kelvin hardware fixed-function vertex
/// shader directly from `key` and vertex-interface key `vk`.
#[must_use]
pub fn ffhw_gen_vs_from_key(k: &FfhwKey, vk: &VshKey, opts: ShaderGenOpts) -> String {
    ffhw_gen_vs_from_key_pts(k, vk, false, opts)
}

/// Generates GLSL 4.50 source for an NV2A Kelvin hardware fixed-function vertex
/// shader from packed program token slots with explicit point-list sizing
/// control `points`.
#[must_use]
pub fn ffhw_gen_vs_pts(
    tokens: &[[u32; 4]],
    vk: &VshKey,
    points: bool,
    opts: ShaderGenOpts,
) -> Option<String> {
    let key = FfhwKey::from_tokens(tokens)?;
    Some(ffhw_gen_vs_from_key_pts(&key, vk, points, opts))
}

/// Generates GLSL 4.50 source for an NV2A Kelvin hardware fixed-function vertex
/// shader from packed program token slots. Returns `None` if `tokens` does not
/// contain an [`FfhwKey`].
#[must_use]
pub fn ffhw_gen_vs(tokens: &[[u32; 4]], vk: &VshKey, opts: ShaderGenOpts) -> Option<String> {
    ffhw_gen_vs_pts(tokens, vk, false, opts)
}

fn spec_fit(c0: f32, i: usize) -> f32 {
    const FIT: [(f64, f64, f64, bool); 9] = [
        (1.000_108_475_163, -9.838_607_076_280, 54.829_089_549_713, false),
        (1.199_164_441_703, -3.292_603_784_852, 7.799_987_995_214, false),
        (8.653_441_252_033, 29.189_473_787_191, 43.586_027_561_823, false),
        (-531.307_758_450_301, 117.398_468_683_934, 113.155_490_738_338, true),
        (-4.662_713_151_292, 1.221_108_944_572, 1.217_360_986_939, true),
        (-124.435_242_105_211, 35.401_219_563_514, 35.408_114_377_045, true),
        (10_672_560.259_502_288, 21_565_843.555_823_743, 10_894_794.336_297_153, false),
        (-51_973_801.463_933_65, -104_199_997.554_352_94, -52_225_454.356_278_46, false),
        (972_270.324_080_004_1, 2_025_882.096_547_174_7, 1_054_898.052_467_488_2, false),
    ];
    let (a, b, c, ratio) = FIT[i];
    let x = f64::from(c0);
    if ratio { (a * x / (b + c * x)) as f32 } else { (a + b * x + c * x * x) as f32 }
}

fn spec_power_of(c0: f32) -> f32 {
    const STEP: [f32; 9] = [
        -0.022_553_958,
        -0.421_539,
        -0.678_715_5,
        -0.838_916_4,
        -0.961_754_5,
        -0.990_773_2,
        -0.994_858_56,
        -0.996_561_05,
        -0.999_547,
    ];
    for (i, &threshold) in STEP.iter().enumerate() {
        if c0 > threshold {
            return spec_fit(c0, i);
        }
    }
    0.0
}

/// Recovers the material specular exponent from the six `SET_SPECULAR_PARAMS`
/// coefficients written by D3D8.
#[must_use]
pub fn ffhw_specular_power(p: &[f32; 6]) -> f32 {
    if p[1] > 0.0 && p[2] < 1.0 {
        return p[2] - 2.0 * p[0];
    }
    if p[0] > 0.0 || p[3] > 0.0 {
        return 0.0001;
    }
    let pw = spec_power_of(p[0]);
    let half = spec_power_of(p[3]);
    if pw == 0.0 || (half > pw && p[0] < -0.1) { 2.0 * half } else { pw }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ff_vs_and_fs_generate_valid_glsl_for_lit_textured_draw() {
        let mut vs = FfVsKey {
            fvf: FVF_XYZ | FVF_NORMAL | FVF_DIFFUSE | (1 << FVF_TEXCOUNT_SHIFT),
            ntex: 1,
            lighting: 1,
            nlights: 2,
            specular: 1,
            normalize: 1,
            fog_src: FOG_SRC_PLANAR,
            ..FfVsKey::default()
        };
        vs.light_type[0] = LIGHT_DIRECTIONAL;
        vs.light_type[1] = LIGHT_SPOT;

        assert!(vs.needs_ubo());
        let vs_src = ff_gen_vs(&vs, ShaderGenOpts::default());
        assert!(vs_src.starts_with("#version 450\n"));
        assert!(vs_src.contains("uniform FfConst"));
        assert!(vs_src.contains("/* light 0 */"));
        assert!(vs_src.contains("/* light 1 */"));
        assert!(vs_src.contains("vFog = abs(ePos.z);"));

        let mut ps = FfPsKey {
            nstages: 1,
            alpha_test: 1,
            alpha_func: 4,
            specular: 1,
            fog: 4,
            ..FfPsKey::default()
        };
        ps.st[0] = FfStage {
            colorop: TOP_MODULATE,
            colorarg1: TA_TEXTURE,
            colorarg2: TA_DIFFUSE,
            alphaop: TOP_SELECTARG1,
            alphaarg1: TA_TEXTURE,
            texture: 1,
            ..FfStage::default()
        };
        let ps_src = ff_gen_fs(&ps, ShaderGenOpts::default());
        assert!(ps_src.contains("GL_EXT_nonuniform_qualifier"));
        assert!(ps_src.contains("(t0 * vDiffuse)"));
        assert!(ps_src.contains("if (!(a > r)) discard;"));
    }

    #[test]
    fn ffhw_key_round_trips_through_tokens_and_emits_vs() {
        let mut k = FfhwKey {
            skin: 1,
            lighting: 1,
            normalize: 1,
            specular: 1,
            separate_spec: 1,
            fog: 3,
            texmat: 0b0011,
            ..FfhwKey::default()
        };
        k.light[0] = 1;
        k.light[1] = 3;
        k.texgen[0][0] = FFHW_TG_EYE;
        k.texgen[1][0] = FFHW_TG_SPHERE;

        let tokens = k.to_tokens();
        assert!(ffhw_is(&tokens));
        assert_eq!(FfhwKey::from_tokens(&tokens), Some(k));

        let vk = VshKey { in_mask: 0x000F, ..VshKey::default() };
        let src = ffhw_gen_vs(&tokens, &vk, ShaderGenOpts::default()).unwrap();
        assert!(src.contains("vec4 sp = XFN(tPos, 0);"));
        assert!(src.contains("mulz(sp.xyzz, rcc4(sp.w)) + c[68].xyzz"));
        assert!(src.contains("/* light 0 */"));
        assert!(src.contains("/* light 1 */"));
        assert!(src.contains("vFog = oFog.x;"));
    }

    #[test]
    fn ffhw_specular_power_handles_low_and_normal_powers() {
        // Low power branch (p[1] > 0 && p[2] < 1)
        assert!((ffhw_specular_power(&[-0.1, 0.5, 0.4, 0.0, 0.0, 0.0]) - 0.6).abs() < 1e-6);
        // Positive c0 (non-D3D) returns minimal power
        assert_eq!(ffhw_specular_power(&[0.5, 0.0, 1.0, 0.0, 0.0, 0.0]), 0.0001);
        // Zero coefficient falls in first fit near power 1.0
        let p1 = ffhw_specular_power(&[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        assert!((p1 - 1.0).abs() < 0.01, "expected ~1.0, got {p1}");
    }
}

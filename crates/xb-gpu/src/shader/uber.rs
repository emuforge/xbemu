//! Uniform-buffer-driven NV2A interpreter ("uber") shaders in GLSL 4.50.
//!
//! Generates generic vertex-program, hardware fixed-function vertex, and
//! pixel-combiner interpreter shaders that read decoded shader instructions and
//! pipeline keys from a UBO (`UberCfg`). These serve as immediate stand-ins
//! while specialized per-key Vulkan pipelines compile asynchronously.

use std::fmt::Write as _;

use crate::vsh_cpu::{Input, Opcode, Output, RegisterType, parse_step};

use super::ff::{
    FFHW_C_AMBIENT, FFHW_C_COMPOSITE, FFHW_C_EMISSION, FFHW_C_EYE, FFHW_C_FOGPLANE,
    FFHW_C_INVMODELVIEW, FFHW_C_LIGHTS, FFHW_C_MODELVIEW, FFHW_C_PARAMS, FFHW_C_POINT,
    FFHW_C_TEXGEN, FFHW_C_TEXMAT, FFHW_C_VPOFF, FFHW_L_AMBIENT, FFHW_L_ATTENUATION, FFHW_L_DIFFUSE,
    FFHW_L_DIRECTION, FFHW_L_HALF, FFHW_L_POSITION, FFHW_L_RANGE, FFHW_L_SPECULAR, FFHW_L_SPOT,
    FFHW_LIGHT_VEC4, FFHW_SLOTS, ffhw_is,
};
use super::psh::{
    PSH_WHITE_AT, PSH_ZCUT, PST_BUMPENVMAP, PST_CLIPPLANE, PST_DOT_RFLCT_SPEC_CONST, PST_DOT_ST,
    PST_DOTPRODUCT, PST_NONE, PST_PASSTHRU, PST_PROJECT2D, PST_PROJECT3D, PshKey, YUV_GLSL,
};
use super::vsh::{VSH_LIB_BODY_GLSL, VSH_MAX_SLOTS, VshKey};
use super::{
    ARL_OVER_GLSL, DITHER_GLSL, FOGNAN_PS_GLSL, FOGNAN_VS_GLSL, NEAREST_WAY_GLSL, NVDOT_GLSL,
    NVPROJ_GLSL, NVRECT_GLSL, POINT_AA_GLSL, SNAP_OUT_GLSL, ShaderGenOpts, WBUF_CALC_GLSL,
    WBUF_IN_GLSL, WBUF_STORE_GLSL, ZW_NUDGE_GLSL, aa_corner_glsl, d24_cut_glsl, fade_glsl,
    glsl_fixed_slots, glsl_lod_bias, mulz_glsl, push_glsl, subpixel_glsl, texel_edge_glsl,
    two_d1_glsl, zclip_glsl, zclip_inv_glsl, znorm_glsl, zrange_glsl,
};

/// Number of `u32` words packed per vertex-program step in `UberCfg`.
pub const UBER_STEP_WORDS: usize = 12;
/// First `u32` word index of packed program steps (or packed `FfhwKey`) in
/// `UberCfg`.
pub const UBER_STEPS_AT: usize = 64;
/// Total number of `u32` words in `UberCfg`.
pub const UBER_WORDS: usize = UBER_STEPS_AT + VSH_MAX_SLOTS * UBER_STEP_WORDS;
/// Total byte size of `UberCfg`.
pub const UBER_BYTES: usize = UBER_WORDS * 4;

/// `UberCfg` word 4 switch: flat shading enabled.
pub const UBER_V_FLAT: u32 = 1;
/// `UberCfg` word 4 switch: specular disabled (`oD1` and `oB1` forced to
/// `(0, 0, 0, 1)`).
pub const UBER_V_SPECOFF: u32 = 2;
/// `UberCfg` word 4 switch: W-buffering enabled.
pub const UBER_V_WBUF: u32 = 8;
/// `UberCfg` word 4 switch: no depth test (`z` clips nothing).
pub const UBER_V_ZFREE: u32 = 16;

/// Push-constant sentinel in `pc.psc[18]` (NaN) signaling vertex-stage D24 step
/// snapping with float offset in `pc.psc[19]`.
pub const UBER_ZSNAP: u32 = 0x7FC0_D240;

/// Uber fragment depth mode: rasterizer depth.
pub const UBER_Z: u32 = 0;
/// Uber fragment depth mode: D24 quantized depth (`PSH_ZCUT`).
pub const UBER_ZCUT: u32 = 1;
/// Uber fragment depth mode: W-buffer depth (`vW`).
pub const UBER_WBUF: u32 = 3;

/// Uber fragment form bit: full texture/combiner feature set.
pub const UBER_FULL: u32 = 1;
/// Uber fragment form bit: point sprite (`gl_PointCoord` on stage 3).
pub const UBER_PSPRITE: u32 = 2;
/// Uber fragment form bit: resolution-scaled 2D four-place sampling.
pub const UBER_2D: u32 = 4;
/// Uber fragment form marker: empty fragment shader (no color write / no drop).
pub const UBER_NONE: u32 = 8;

/// Packed `UberCfg` UBO payload (`UBER_WORDS` `u32` words).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UberCfg {
    /// Raw UBO words (`0..64` keys, `64..` packed VSH steps or `FfhwKey`).
    pub words: [u32; UBER_WORDS],
}

impl Default for UberCfg {
    fn default() -> Self {
        Self::new()
    }
}

impl UberCfg {
    /// Creates a zero-initialized [`UberCfg`].
    #[must_use]
    pub const fn new() -> Self {
        Self { words: [0; UBER_WORDS] }
    }

    /// Packs vertex and optional pixel keys into words `0..UBER_STEPS_AT`.
    pub fn pack_keys(&mut self, vk: &VshKey, pk: Option<&PshKey>, nsteps: u32) {
        uber_pack_keys(vk, pk, nsteps, &mut self.words);
    }

    /// Packs decoded vertex-program steps into words `UBER_STEPS_AT..`,
    /// returning the number of steps packed (`0` on decode failure or missing
    /// final flag).
    pub fn pack_vsh(&mut self, tokens: &[[u32; 4]]) -> usize {
        uber_pack_vsh(tokens, &mut self.words)
    }

    /// Packs an [`super::ff::FfhwKey`] token block into words `UBER_STEPS_AT..`.
    pub fn pack_ffhw(&mut self, tokens: &[[u32; 4]]) -> bool {
        uber_pack_ffhw(tokens, &mut self.words)
    }

    /// Returns the packed configuration words as a slice.
    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        &self.words
    }
}

/// Configuration for generating an uber vertex shader via [`uber_gen_vs`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct UberVsCfg {
    /// Descriptor set index holding the `UberCfg` UBO (`binding = 0`).
    pub set: u32,
    /// When `true`, emit the hardware fixed-function interpreter instead of the
    /// vertex-program microcode interpreter.
    pub fixed_function: bool,
    /// Device quirk and descriptor options.
    pub opts: ShaderGenOpts,
}

/// Configuration for generating an uber fragment shader via [`uber_gen_fs`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct UberFsCfg {
    /// Descriptor set index holding the `UberCfg` UBO (`binding = 0`).
    pub set: u32,
    /// Depth output mode from [`uber_fs_depth`]: `0` rasterizer depth, `1`
    /// D24 quantized depth (`PSH_ZCUT`), `3` W-buffering depth (`vW`).
    pub depth: u32,
    /// Enable the full feature set (shadow buffers, bump-env, dot-product and
    /// dependent stages, signed channels) from [`uber_fs_full`].
    pub full: bool,
    /// Device quirk and descriptor options.
    pub opts: ShaderGenOpts,
}

const fn reg_type_code(rt: RegisterType) -> u32 {
    match rt {
        RegisterType::None => 0,
        RegisterType::Temporary => 1,
        RegisterType::Input => 2,
        RegisterType::Output => 3,
        RegisterType::Context => 4,
        RegisterType::Address => 5,
    }
}

const fn opcode_code(op: Opcode) -> u32 {
    match op {
        Opcode::Nop => 0,
        Opcode::Mov => 1,
        Opcode::Mul => 2,
        Opcode::Add => 3,
        Opcode::Mad => 4,
        Opcode::Dp3 => 5,
        Opcode::Dph => 6,
        Opcode::Dp4 => 7,
        Opcode::Dst => 8,
        Opcode::Min => 9,
        Opcode::Max => 10,
        Opcode::Slt => 11,
        Opcode::Sge => 12,
        Opcode::Arl => 13,
        Opcode::Rcp => 14,
        Opcode::Rcc => 15,
        Opcode::Rsq => 16,
        Opcode::Exp => 17,
        Opcode::Log => 18,
        Opcode::Lit => 19,
    }
}

fn pack_input_word(input: &Input) -> u32 {
    let mut sw = 0u32;
    for (i, &lane) in input.swizzle.iter().enumerate() {
        sw |= ((lane.index() as u32) & 3) << (2 * i);
    }
    let rel = input.reg_type == RegisterType::Context && input.is_relative;
    (reg_type_code(input.reg_type) & 7)
        | ((input.index & 255) << 3)
        | (sw << 11)
        | if input.is_negated { 1 << 19 } else { 0 }
        | if rel { 1 << 20 } else { 0 }
}

fn pack_output_word(output: &Output) -> u32 {
    (reg_type_code(output.reg_type) & 7)
        | ((output.index & 255) << 3)
        | ((u32::from(output.writemask.bits()) & 15) << 11)
}

/// Decodes `tokens` via [`crate::vsh_cpu::parse_step`] and packs each step into
/// `cfg[UBER_STEPS_AT..]` in the 12-word layout read by the uber vertex shader.
///
/// Returns the number of packed steps, or `0` if a slot fails to decode, no
/// step has `is_final` set, or `cfg` is too short.
pub fn uber_pack_vsh(tokens: &[[u32; 4]], cfg: &mut [u32]) -> usize {
    let mut n = 0usize;
    for token in tokens.iter().take(VSH_MAX_SLOTS) {
        let Ok(st) = parse_step(token) else {
            return 0;
        };
        let base = UBER_STEPS_AT + UBER_STEP_WORDS * n;
        let Some(w) = cfg.get_mut(base..base + UBER_STEP_WORDS) else {
            return 0;
        };
        w.fill(0);
        w[0] = (opcode_code(st.mac.opcode) & 31) | ((opcode_code(st.ilu.opcode) & 31) << 8);
        for i in 0..3 {
            w[1 + i] = pack_input_word(&st.mac.inputs[i]);
            w[6 + i] = pack_input_word(&st.ilu.inputs[i]);
        }
        w[4] = pack_output_word(&st.mac.outputs[0]) | (pack_output_word(&st.mac.outputs[1]) << 16);
        w[9] = pack_output_word(&st.ilu.outputs[0]) | (pack_output_word(&st.ilu.outputs[1]) << 16);
        n += 1;
        if st.is_final {
            return n;
        }
    }
    0
}

/// Copies a 3-slot hardware fixed-function key from `tokens` into
/// `cfg[UBER_STEPS_AT..UBER_STEPS_AT + 12]`. Returns `false` if `tokens` is not
/// an `FfhwKey` or `cfg` is too short.
pub fn uber_pack_ffhw(tokens: &[[u32; 4]], cfg: &mut [u32]) -> bool {
    if !ffhw_is(tokens) {
        return false;
    }
    let Some(dst) = cfg.get_mut(UBER_STEPS_AT..UBER_STEPS_AT + FFHW_SLOTS * 4) else {
        return false;
    };
    for (slot_idx, slot) in tokens[..FFHW_SLOTS].iter().enumerate() {
        dst[slot_idx * 4..slot_idx * 4 + 4].copy_from_slice(slot);
    }
    true
}

/// Packs vertex-key and optional pixel-key words into `cfg[0..UBER_STEPS_AT]`.
///
/// # Panics
///
/// Panics if `cfg.len() < UBER_STEPS_AT`.
pub fn uber_pack_keys(vk: &VshKey, pk: Option<&PshKey>, nsteps: u32, cfg: &mut [u32]) {
    assert!(cfg.len() >= UBER_STEPS_AT, "uber config buffer shorter than UBER_STEPS_AT");
    cfg[..UBER_STEPS_AT].fill(0);
    cfg[0] = vk.in_mask;
    cfg[1] = u32::from(vk.int_mask) | (u32::from(vk.cmp_mask) << 16);
    cfg[2] = u32::from(vk.w1_mask);
    cfg[3] = 0;
    cfg[4] = if vk.flat != 0 { UBER_V_FLAT } else { 0 }
        | if vk.spec_off != 0 { UBER_V_SPECOFF } else { 0 }
        | if vk.wbuf != 0 { UBER_V_WBUF } else { 0 }
        | if vk.zfree != 0 { UBER_V_ZFREE } else { 0 }
        | (u32::from(vk.fog_table) << 8);
    cfg[5] = nsteps;
    if let Some(pk) = pk {
        cfg[8..16].copy_from_slice(&pk.rgb_in);
        cfg[16..24].copy_from_slice(&pk.rgb_out);
        cfg[24..32].copy_from_slice(&pk.alpha_in);
        cfg[32..40].copy_from_slice(&pk.alpha_out);
        cfg[40] = pk.final_abcd;
        cfg[41] = pk.final_efg;
        cfg[42] = pk.count;
        cfg[43] = pk.tex_modes;
        cfg[44] = pk.dot_map;
        cfg[45] = pk.input_tex;
        cfg[46] = pk.compare;
        cfg[47..51].copy_from_slice(&pk.ckey);
        cfg[51] = u32::from(pk.alpha_test)
            | (u32::from(pk.alpha_func) << 1)
            | (u32::from(pk.fog) << 4)
            | (u32::from(pk.fog_abs) << 8)
            | (u32::from(pk.out_bgra) << 9)
            | (u32::from(pk.specular) << 10)
            | (u32::from(pk.flat) << 11)
            | (u32::from(pk.alpha_kill) << 12)
            | (u32::from(pk.two_side) << 16)
            | (u32::from(pk.vol) << 20);
        cfg[52] = u32::from(pk.shadow)
            | (u32::from(pk.shadow_fmt) << 8)
            | (u32::from(pk.shadow_col) << 16);
        cfg[53] = u32::from(pk.dither) | (u32::from(pk.sblend) << 8) | (u32::from(pk.two_d) << 16);
    }
}

// ---- Vertex stage interpreter GLSL ----

fn write_vs_head(out: &mut String, set: u32, opts: ShaderGenOpts) {
    let u_vec4s = UBER_WORDS / 4;
    let _ = write!(
        out,
        "layout(set = 1, binding = 0, std140) uniform VshConst {{ vec4 c[192]; vec4 vcur[16]; }};\n\
         layout(set = {set}, binding = 0, std140) uniform UberCfg {{ uvec4 u[{u_vec4s}]; }};\n\
         invariant gl_Position;\n\
         layout(location = 0) in vec4 vin[16];\n\
         layout(location = 0) out vec4 vDiffuse;\n\
         layout(location = 1) out vec4 vSpecular;\n\
         layout(location = 2) out vec4 vTex0;\n\
         layout(location = 3) out vec4 vTex1;\n\
         layout(location = 4) out vec4 vTex2;\n\
         layout(location = 5) out vec4 vTex3;\n\
         layout(location = 6) out float vFog;\n\
         layout(location = 7) out vec4 vBack0;\n\
         layout(location = 8) out vec4 vBack1;\n\
         layout(location = 9) out float vW;\n\
         layout(location = 18) flat out vec4 vDiffuseF;\n\
         layout(location = 19) flat out vec4 vSpecularF;\n\
         layout(location = 20) flat out vec4 vBack0F;\n\
         layout(location = 21) flat out vec4 vBack1F;\n"
    );
    out.push_str(SNAP_OUT_GLSL);
    out.push_str("uint cw(uint i) { return u[i >> 2][i & 3u]; }\n");
    out.push_str(mulz_glsl(opts.mulz_min));
    out.push_str(NVDOT_GLSL);
    out.push_str(VSH_LIB_BODY_GLSL);
    let mad_expr = if opts.mulz_min { "madz(a, b, c3)" } else { "mulz(a, b) + c3" };
    let _ = write!(
        out,
        "vec4 R[12];\n\
         vec4 O[16];\n\
         vec4 V[16];\n\
         int A0;\n\
         bool fogw;\n\
         vec4 rd(uint w) {{\n\
           uint ty = w & 7u, ix = (w >> 3) & 255u;\n\
           vec4 v = vec4(0.0);\n\
           if (ty == 1u) v = ix == 12u ? O[0] : R[min(ix, 11u)];\n\
           else if (ty == 2u) v = V[ix & 15u];\n\
           else if (ty == 4u) v = c[((w >> 20) & 1u) != 0u ? clamp(A0 + int(ix), 0, 191) : int(ix % 192u)];\n\
           uint sw = (w >> 11) & 255u;\n\
           v = vec4(v[sw & 3u], v[(sw >> 2) & 3u], v[(sw >> 4) & 3u], v[(sw >> 6) & 3u]);\n\
           return ((w >> 19) & 1u) != 0u ? -v : v;\n\
         }}\n\
         vec4 op(uint o, vec4 a, vec4 b, vec4 c3) {{\n\
           switch (o) {{\n\
           case 1u: return a;\n\
           case 2u: return mulz(a, b);\n\
           case 3u: return a + b;\n\
           case 4u: return {mad_expr};\n\
           case 5u: return vec4(nvdot(vec4(a.xyz, 0.0), vec4(b.xyz, 0.0)));\n\
           case 6u: return vec4(nvdot(vec4(a.xyz, 1.0), b));\n\
           case 7u: return vec4(nvdot(a, b));\n\
           case 8u: return dst4(a, b);\n\
           case 9u: return min(a, b);\n\
           case 10u: return max(a, b);\n\
           case 11u: return vec4(lessThan(a, b));\n\
           case 12u: return vec4(greaterThanEqual(a, b));\n\
           case 13u: return a;\n\
           case 14u: return rcp4(a.x);\n\
           case 15u: return rcc4(a.x);\n\
           case 16u: return rsq4(a.x);\n\
           case 17u: return exp4(a.x);\n\
           case 18u: return log4(a.x);\n\
           case 19u: return lit4(a);\n\
           }}\n\
           return vec4(0.0);\n\
         }}\n\
         void wr(uint w, vec4 v) {{\n\
           uint ty = w & 7u, ix = (w >> 3) & 255u, m = (w >> 11) & 15u;\n\
           bvec4 mk = bvec4((m & 8u) != 0u, (m & 4u) != 0u, (m & 2u) != 0u, (m & 1u) != 0u);\n\
           if (ty == 1u && m != 0u) {{\n\
             if (ix == 12u) O[0] = mix(O[0], v, mk); else {{ uint r = ix % 12u; R[r] = mix(R[r], v, mk); }}\n\
           }} else if (ty == 3u && m != 0u) {{\n\
             if ((ix & 15u) == 5u) {{ O[5].x = (m & 1u) != 0u ? v.w : (m & 2u) != 0u ? v.z : (m & 4u) != 0u ? v.y : v.x;\n\
               fogw = true; }} else {{ uint r = ix & 15u; O[r] = mix(O[r], v, mk); }}\n\
           }} else if (ty == 5u) {{\n\
             A0 = int(floor(v.x + {ARL_OVER_GLSL}));\n\
           }}\n\
         }}\n"
    );
}

const VS_MAIN_PROLOGUE: &str = "\
void main() {\n\
  vSnap = vec2(0.0);\n\
  vKey = vec3(0.0);\n\
  uint inm = cw(0u), cmpm = cw(1u) >> 16, w1m = cw(2u) & 0xFFFFu;\n\
  uint fl = cw(4u);\n\
  for (int i = 0; i < 16; i++) {\n\
    uint bit = 1u << uint(i);\n\
    vec4 a = vin[i];\n\
    if ((inm & bit) == 0u) {\n\
      V[i] = vcur[i];\n\
    } else if ((cmpm & bit) != 0u) {\n\
      int p = int(a.x) | (int(a.y) << 16);\n\
      V[i] = vec4(vec3(bitfieldExtract(p, 0, 11), bitfieldExtract(p, 11, 11), bitfieldExtract(p, 22, 10)) /\n\
                  vec3(1023.0, 1023.0, 511.0), 1.0);\n\
    } else {\n\
      V[i] = (w1m & bit) != 0u ? vec4(a.xyz, 1.0) : a;\n\
    }\n\
    if ((inm & (inm >> 16) & bit) != 0u) V[i] = vec4(V[i].xy, 0.0, V[i].z);\n\
  }\n\
  for (int i = 0; i < 12; i++) R[i] = vec4(0.0);\n\
  for (int i = 0; i < 16; i++) O[i] = vec4(0.0, 0.0, 0.0, 1.0);\n\
  O[6].x = float(cw(3u)) / 8.0;\n\
  A0 = 0;\n\
  fogw = false;\n";

fn write_vs_tail(out: &mut String, opts: ShaderGenOpts) {
    let zmask = UBER_V_WBUF | UBER_V_ZFREE;
    let _ = write!(
        out,
        "  vec4 oPos = O[0], oD0 = O[3], oD1 = O[4], oFog = O[5], oPts = O[6], oB0 = O[7], oB1 = O[8];\n\
         \x20 bool so = (fl & {UBER_V_SPECOFF}u) != 0u;\n\
         \x20 vDiffuse = clamp(oD0, 0.0, 1.0);\n\
         \x20 vSpecular = so ? vec4(0.0, 0.0, 0.0, 1.0) : clamp(oD1, 0.0, 1.0);\n\
         \x20 vBack0 = clamp(oB0, 0.0, 1.0);\n\
         \x20 vBack1 = so ? vec4(0.0, 0.0, 0.0, 1.0) : clamp(oB1, 0.0, 1.0);\n\
         \x20 vDiffuseF = vDiffuse; vSpecularF = vSpecular; vBack0F = vBack0; vBack1F = vBack1;\n\
         \x20 vTex0 = O[9]; vTex1 = O[10]; vTex2 = O[11]; vTex3 = O[12];\n\
         \x20 uint ft = (fl >> 8) & 255u;\n\
         \x20 vFog = fogw ? oFog.x : ft != 0u ? 0.0 : 1.0;\n\
         \x20 gl_PointSize = clamp(oPts.x, 1.0, 63.875) * float(max((pc.flags >> 16) & 255u, 1u)) * {POINT_AA_GLSL};\n\
         \x20 float w = oPos.w;\n\
         \x20 if (w == 0.0) w = 1.0;\n\
         \x20 if (isinf(w)) w = w > 0.0 ? uintBitsToFloat(0x5F800000u) : uintBitsToFloat(0xDF800000u);\n\
         \x20 vec2 scr = oPos.xy;\n"
    );
    out.push_str(&subpixel_glsl("scr", "w"));
    out.push_str(&aa_corner_glsl("scr"));
    out.push_str(&texel_edge_glsl("scr"));
    let _ = write!(
        out,
        "  vec2 ndc = scr * pc.vp + vec2(-1.0, 1.0);\n\
         \x20 if (pc.psc[18] == {UBER_ZSNAP}u) oPos.z = (oPos.z > 0.0 && oPos.z < 16777215.0 ? roundEven(oPos.z) : oPos.z) +\n\
         \x20                                          uintBitsToFloat(pc.psc[19]);\n"
    );
    out.push_str(&znorm_glsl("oPos.z", "zN"));
    out.push_str(&zrange_glsl("zN"));
    if opts.zinv {
        out.push_str(&zclip_inv_glsl("zN", "w", "zC"));
    } else {
        out.push_str(&zclip_glsl("zN", "w", "zC"));
    }
    let _ = writeln!(out, "  gl_Position = vec4(ndc * w, (fl & {zmask}u) != 0u ? 0.0 : zC, w);");
    if opts.fognan {
        out.push_str(FOGNAN_VS_GLSL);
    }
    if opts.zw_nudge {
        out.push_str(ZW_NUDGE_GLSL);
    }
    out.push_str("  vW = w;\n}\n");
}

const FF_INTERP_BODY: &str = "\
  vec4 pos = V[0], n4 = vec4(V[2].xyz, 0.0), tPos;\n\
  vec3 tN;\n\
  uint sk = kb(4u);\n\
  if (sk == 0u || sk > 6u) {\n\
    tPos = XF(pos, CMV);\n\
    tN = XF(n4, CIMV).xyz;\n\
  } else {\n\
    uint n = (sk + 3u) / 2u;\n\
    bool mw = (sk & 1u) != 0u;\n\
    tPos = vec4(0.0);\n\
    tN = vec3(0.0);\n\
    float wn = 1.0, wi;\n\
    for (uint i = 0u; i < n; i++) {\n\
      if (mw && i == n - 1u) wi = wn;\n\
      else { wi = V[1][i]; if (mw) wn -= wi; }\n\
      tPos += XF(pos, CMV + 4 * int(i)) * wi;\n\
      tN += XF(n4, CIMV + 4 * int(i)).xyz * wi;\n\
    }\n\
  }\n\
  if (kb(6u) != 0u) tN = normalize(tN);\n\
  for (int s = 0; s < 4; s++) {\n\
    vec4 t = V[9 + s];\n\
    for (int j = 0; j < 4; j++) {\n\
      uint g = kb(24u + uint(4 * s + j));\n\
      int pl = CTG + 4 * s + j;\n\
      if (g == 1u) t[j] = dot(c[pl], tPos);\n\
      else if (g == 2u) t[j] = dot(c[pl], pos);\n\
      else if (g == 3u && j < 2) { vec3 r = reflect(normalize(tPos.xyz), tN);\n\
        t[j] = r[j] / (2.0 * length(r + vec3(0.0, 0.0, 1.0))) + 0.5; }\n\
      else if (g == 4u && j < 3) t[j] = reflect(normalize(tPos.xyz), tN)[j];\n\
      else if (g == 5u && j < 3) t[j] = tN[j];\n\
    }\n\
    if (((kb(40u) >> uint(s)) & 1u) != 0u) t = XF(t, CTM + 4 * s);\n\
    O[9 + s] = t;\n\
  }\n\
  uint lt = kb(5u);\n\
  vec4 fD0, fD1;\n\
  if (lt == 0u) {\n\
    fD0 = V[3]; fD1 = V[4];\n\
  } else {\n\
    uint s0 = kb(12u), s1 = kb(13u), s2 = kb(14u), s3 = kb(15u);\n\
    float a = s2 == 1u ? V[3].a : s2 == 2u ? V[4].a : c[CAMB].w;\n\
    fD0 = vec4((s1 == 0u ? c[CAMB].rgb : srgb(s1)) * c[CEMI].rgb + (s0 == 0u ? c[CAMB].rgb : srgb(s0)), a);\n\
    fD1 = vec4(0.0, 0.0, 0.0, V[4].a);\n\
    bool le = kb(7u) != 0u;\n\
    vec3 eyeV = le ? normalize(c[CEYE].xyz / c[CEYE].w - tPos.xyz / tPos.w) : vec3(0.0, 0.0, -1.0);\n\
    [[dont_unroll]] for (int li = 0; li < 8; li++) {\n\
      uint t = kb(16u + uint(li));\n\
      if (t == 0u) continue;\n\
      int L = CL + LV * li;\n\
      float att = 1.0, nl, nh;\n\
      bool lit = true;\n\
      if (t == 1u) {\n\
        vec3 Ld = normalize(c[L + LDIR].xyz);\n\
        nl = max(dot(tN, Ld), 0.0);\n\
        nh = le ? max(dot(tN, normalize(Ld + eyeV)), 0.0) : max(dot(tN, c[L + LHALF].xyz), 0.0);\n\
      } else {\n\
        vec3 VP = c[L + LPOS].xyz - tPos.xyz / tPos.w;\n\
        float d = length(VP);\n\
        lit = d <= c[L + LRNG].x;\n\
        VP = normalize(VP);\n\
        vec3 at = c[L + LATT].xyz;\n\
        att = 1.0 / (at.x + at.y * d + at.z * d * d);\n\
        nl = max(dot(tN, VP), 0.0);\n\
        nh = max(dot(tN, normalize(VP + eyeV)), 0.0);\n\
        if (t == 3u) {\n\
          vec4 sd = c[L + LSPOT];\n\
          float inv = 1.0 / length(sd.xyz), cphi = -inv * sd.w;\n\
          float sdv = dot(sd.xyz, VP), rho = inv * sdv;\n\
          if (rho <= cphi) att = 0.0;\n\
          else if (rho <= inv + cphi) att *= sdv + sd.w;\n\
        }\n\
      }\n\
      if (lit) {\n\
        float pf = nl == 0.0 || nh == 0.0 ? 0.0 : pow(nh, c[CPAR].x);\n\
        fD0.rgb += c[L + LAMB].rgb * att;\n\
        fD0.rgb += srgb(s2) * c[L + LDIF].rgb * (att * nl);\n\
        fD1.rgb += srgb(s3) * c[L + LSPC].rgb * (att * pf);\n\
      }\n\
    }\n\
  }\n\
  vec4 fB0 = V[7], fB1 = V[8];\n\
  if (kb(10u) == 0u) {\n\
    fD1 = vec4(0.0, 0.0, 0.0, 1.0); fB1 = vec4(0.0, 0.0, 0.0, 1.0);\n\
  } else {\n\
    if (kb(8u) == 0u) {\n\
      if (lt != 0u) fD0.rgb += fD1.rgb;\n\
      fD1 = V[4];\n\
    }\n\
    if (kb(9u) == 0u) { fD1.a = 1.0; fB1.a = 1.0; }\n\
  }\n\
  O[3] = fD0; O[4] = fD1; O[7] = fB0; O[8] = fB1;\n\
  uint fg = kb(11u);\n\
  fogw = fg != 0u;\n\
  if (fogw) {\n\
    uint m = fg - 1u;\n\
    vec3 fE = tPos.w != 0.0 && tPos.w != 1.0 ? tPos.xyz / tPos.w : tPos.xyz;\n\
    O[5].x = m == 0u ? clamp(V[4].a, 0.0, 1.0) : m == 1u ? length(fE) : m == 2u ? dot(c[CFP].xyz, fE) + c[CFP].w :\n\
             m == 3u ? abs(dot(c[CFP].xyz, fE) + c[CFP].w) : V[5].x;\n\
  }\n\
  if (kb(41u) != 0u) {\n\
    float de = length(tPos.xyz);\n\
    float pmin = min(c[CPT + 1].w, 63.875), pmax = min(c[CPT].w + pmin, 63.875);\n\
    O[6].x = clamp((inversesqrt(c[CPT].x + c[CPT].y * de + c[CPT].z * de * de) + c[CPT + 1].z) * c[CPT].w +\n\
                   c[CPT + 1].w, pmin, pmax);\n\
  } else {\n\
    O[6].x = max(c[CPAR].z, 1.0);\n\
  }\n\
  vec4 sp = XFN(sk != 0u ? tPos : pos, CC);\n\
  float aw = clamp(abs(sp.w), 5.421011e-20, 1.8446744e19);\n\
  float sw = sp.w < 0.0 ? -aw : aw;\n\
  O[0] = vec4((mulz(sp.xyzz, rcc4(sp.w)) + c[CVP].xyzz).xyz, sw);\n";

/// Generates GLSL 4.50 source for the uber hardware fixed-function vertex
/// interpreter shader.
#[must_use]
pub fn uber_gen_ff_vs(set: u32, opts: ShaderGenOpts) -> String {
    let mut out = String::with_capacity(12288);
    let _ = write!(
        out,
        "#version 450\n#extension GL_EXT_control_flow_attributes : enable\n{}",
        push_glsl(opts.push_ssbo)
    );
    write_vs_head(&mut out, set, opts);
    let _ = write!(
        out,
        "const int CC = {FFHW_C_COMPOSITE}, CMV = {FFHW_C_MODELVIEW}, CIMV = {FFHW_C_INVMODELVIEW}, \
         CTM = {FFHW_C_TEXMAT}, CTG = {FFHW_C_TEXGEN}, CVP = {FFHW_C_VPOFF}, CFP = {FFHW_C_FOGPLANE}, CEYE = {FFHW_C_EYE};\n\
         const int CAMB = {FFHW_C_AMBIENT}, CEMI = {FFHW_C_EMISSION}, CPAR = {FFHW_C_PARAMS}, \
         CPT = {FFHW_C_POINT}, CL = {FFHW_C_LIGHTS}, LV = {FFHW_LIGHT_VEC4};\n\
         const int LAMB = {FFHW_L_AMBIENT}, LDIF = {FFHW_L_DIFFUSE}, LSPC = {FFHW_L_SPECULAR}, \
         LRNG = {FFHW_L_RANGE}, LHALF = {FFHW_L_HALF}, LDIR = {FFHW_L_DIRECTION}, \
         LSPOT = {FFHW_L_SPOT}, LPOS = {FFHW_L_POSITION}, LATT = {FFHW_L_ATTENUATION};\n\
         uint kb(uint i) {{ return (cw({UBER_STEPS_AT}u + (i >> 2)) >> (8u * (i & 3u))) & 255u; }}\n\
         vec4 XF(vec4 v, int b) {{ return vec4(dot(v, c[b]), dot(v, c[b + 1]), dot(v, c[b + 2]), dot(v, c[b + 3])); }}\n\
         vec4 XFN(vec4 v, int b) {{ return vec4(nvdot(v, c[b]), nvdot(v, c[b + 1]), nvdot(v, c[b + 2]), nvdot(v, c[b + 3])); }}\n\
         vec3 srgb(uint s) {{ return s == 1u ? V[3].rgb : s == 2u ? V[4].rgb : vec3(1.0); }}\n"
    );
    out.push_str(VS_MAIN_PROLOGUE);
    out.push_str(FF_INTERP_BODY);
    write_vs_tail(&mut out, opts);
    out
}

/// Generates GLSL 4.50 source for an uber vertex shader (vertex-program
/// microcode interpreter when `!cfg.fixed_function`, or hardware fixed-function
/// interpreter when `cfg.fixed_function`).
#[must_use]
pub fn uber_gen_vs(cfg: &UberVsCfg) -> String {
    if cfg.fixed_function {
        return uber_gen_ff_vs(cfg.set, cfg.opts);
    }
    let mut out = String::with_capacity(8192);
    let _ = write!(out, "#version 450\n{}", push_glsl(cfg.opts.push_ssbo));
    write_vs_head(&mut out, cfg.set, cfg.opts);
    out.push_str(VS_MAIN_PROLOGUE);
    let _ = write!(
        out,
        "  uint ns = min(cw(5u), {VSH_MAX_SLOTS}u);\n\
         \x20 for (uint s = 0u; s < ns; s++) {{\n\
         \x20   uint b = {UBER_STEPS_AT}u + s * {UBER_STEP_WORDS}u, w0 = cw(b), mo = w0 & 31u, io = (w0 >> 8) & 31u;\n\
         \x20   vec4 m = vec4(0.0), il = vec4(0.0);\n\
         \x20   if (mo != 0u) m = op(mo, rd(cw(b + 1u)), rd(cw(b + 2u)), rd(cw(b + 3u)));\n\
         \x20   if (io != 0u) il = op(io, rd(cw(b + 6u)), rd(cw(b + 7u)), rd(cw(b + 8u)));\n\
         \x20   if (mo != 0u) {{ uint o = cw(b + 4u); wr(o & 0xFFFFu, m); wr(o >> 16, m); }}\n\
         \x20   if (io != 0u) {{ uint o = cw(b + 9u); wr(o & 0xFFFFu, il); wr(o >> 16, il); }}\n\
         \x20 }}\n\
         \x20 if (!fogw) {{ int m = gl_VertexIndex % 6; O[5].x = pc.mvp[m >> 2][m & 3]; fogw = true; }}\n"
    );
    write_vs_tail(&mut out, cfg.opts);
    out
}

// ---- Fragment stage interpreter GLSL ----

const FS_HELPERS: &str = "\
uint cw(uint i) { return u[i >> 2][i & 3u]; }\n\
vec4 col(uint c) { return unpackUnorm4x8(c).zyxw; }\n";

const FS_SAMPLERS_AND_COMBINERS: &str = "\
uint gVb;\n\
vec2 rect(uint s, vec2 uv) {\n\
  if ((gVb & 0x20u) != 0u) {\n\
    uint r = floatBitsToUint(pc.scr[s]);\n\
    if (r != 0u)\n\
      uv = nvrectr(uv, r, (pc.flags & (256u << s)) != 0u ? 0.5 / float(pc.flags >> 24) : 0.5);\n\
  } else if ((gVb & 0x10u) != 0u) {\n\
    uint r = floatBitsToUint(pc.fog.w);\n\
    if (r != 0u && s == ((r >> 28 & 1u) | (r >> 30 & 2u)))\n\
      uv = nvrect(uv, (pc.flags & (256u << s)) != 0u ? 0.5 / float(pc.flags >> 24) : 0.5);\n\
  }\n\
  return uv;\n\
}\n\
vec4 samp(uint s, vec2 uv, vec2 nd) {\n\
  uint tw = pc.tex[s], ti = tw & 0xFFFFu, si = (tw >> 16) & 0x0FFFu;\n\
#if UB_BORDER\n\
  bool bd = ((cw(46u) >> (25u + s)) & 1u) != 0u;\n\
  vec4 e = vec4(0.0);\n\
#endif\n\
  uint cv = (tw >> 29) & 3u, nt = cv == 0u ? 1u : cv == 1u ? 3u : 4u;\n\
  vec2 sz = vec2(textureSize(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[0]), 0)), dv = vec2(1.0);\n\
  if ((pc.flags & (1u << s)) != 0u)\n\
    dv = sz / ((pc.flags & (256u << s)) != 0u ? float(pc.flags >> 24) : 1.0);\n\
  uv = rect(s, uv) / dv;\n\
  if ((tw & 0x80000000u) != 0u) uv += nd * (1.0 / 256.0) / sz;\n\
  vec4 c = vec4(0.0);\n\
  [[dont_unroll]] for (uint j = 0u; j < nt; j++) {\n\
    vec2 o = vec2(0.0);\n\
    if (cv == 1u && j != 0u) o = vec2(j == 1u ? -1.0 : 1.0, 0.5);\n\
    if (cv >= 2u) o = vec2((j & 1u) != 0u ? 0.5 : -0.5, (j & 2u) != 0u ? 0.5 : -0.5);\n\
    o = uv + o / sz;\n\
    float w = cv == 0u ? 1.0 : cv == 1u && j == 0u ? 0.5 : 0.25;\n\
#if UB_2D && UB_BORDER\n\
    if (bd && gQ && gG) e += textureLod(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si | UB_WHITE_AT)]), o, gL) * w;\n\
    if (bd && gQ && !gG) e += textureGrad(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si | UB_WHITE_AT)]), o, gX / dv, gY / dv) * w;\n\
#endif\n\
#if UB_2D\n\
    if (gQ && gG) { c += textureLod(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), o, gL) * w; continue; }\n\
    if (gQ) { c += textureGrad(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), o, gX / dv, gY / dv) * w; continue; }\n\
#endif\n\
    c += texture(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), o) * w;\n\
#if UB_BORDER\n\
    if (bd) e += texture(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si | UB_WHITE_AT)]), o) * w;\n\
#endif\n\
  }\n\
#if UB_BORDER\n\
  if (bd) c += (e - c) * col(cw(47u + s));\n\
#endif\n\
  return c;\n\
}\n\
vec4 sgn4(vec4 c) {\n\
  vec4 v = floor(c * 255.0 + 0.5);\n\
  return max(mix(v, v - 256.0, greaterThanEqual(v, vec4(128.0))) / 127.0, -1.0);\n\
}\n\
float bil(vec4 c, vec2 w) { return mix(mix(c.w, c.z, w.x), mix(c.x, c.y, w.x), w.y); }\n\
vec4 sbilod(uint ti, uint si, vec2 uv, int l) {\n\
  vec2 sz = vec2(textureSize(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[0]), l));\n\
  vec2 p = uv * sz - 0.5, i = floor(p), w = p - i;\n\
  float lv = float(l);\n\
  vec4 t00 = sgn4(textureLod(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), (i + vec2(0.5, 0.5)) / sz, lv));\n\
  vec4 t10 = sgn4(textureLod(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), (i + vec2(1.5, 0.5)) / sz, lv));\n\
  vec4 t01 = sgn4(textureLod(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), (i + vec2(0.5, 1.5)) / sz, lv));\n\
  vec4 t11 = sgn4(textureLod(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), (i + vec2(1.5, 1.5)) / sz, lv));\n\
  mat4 c = transpose(mat4(t01, t11, t10, t00));\n\
  return vec4(bil(c[0], w), bil(c[1], w), bil(c[2], w), bil(c[3], w));\n\
}\n\
vec4 samps(uint s, vec2 uv, vec4 f, bvec4 m, bool pt) {\n\
  uint ti = pc.tex[s] & 0xFFFFu, si = (pc.tex[s] >> 16) & 0x0FFFu;\n\
  uv = rect(s, uv);\n\
  if ((pc.flags & (1u << s)) != 0u)\n\
    uv /= vec2(textureSize(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[0]), 0)) /\n\
          ((pc.flags & (256u << s)) != 0u ? float(pc.flags >> 24) : 1.0);\n\
  int nl = textureQueryLevels(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]));\n\
  if (pt)\n\
    return mix(f, sgn4(f), m);\n\
  if (nl > 1) {\n\
    float lx = textureQueryLod(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv).x;\n\
    int l0 = clamp(int(floor(lx)), 0, nl - 1);\n\
    float lf = clamp(lx - float(l0), 0.0, 1.0);\n\
    vec4 v = sbilod(ti, si, uv, l0);\n\
    if (lf > 0.0 && l0 + 1 < nl) v = mix(v, sbilod(ti, si, uv, l0 + 1), lf);\n\
    return mix(f, v, m);\n\
  }\n\
  vec2 w = fract(uv * vec2(textureSize(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[0]), 0)) - 0.5);\n\
  vec4 r = sgn4(textureGather(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv, 0));\n\
  vec4 g = sgn4(textureGather(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv, 1));\n\
  vec4 b = sgn4(textureGather(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv, 2));\n\
  vec4 a = sgn4(textureGather(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv, 3));\n\
  return mix(f, vec4(bil(r, w), bil(g, w), bil(b, w), bil(a, w)), m);\n\
}\n\
vec3 dmap(uint m, vec4 c) {\n\
  if (m == 0u) return c.rgb;\n\
  if (m == 4u) { uvec4 i = uvec4(c * 255.0 + 0.5);\n\
    return vec3(float(i.a << 8 | i.r), float(i.g << 8 | i.b), 65535.0) / 65535.0; }\n\
  if (m == 3u) { vec3 v = floor(c.rgb * 255.0 + 0.5);\n\
    return mix(v, v - 256.0, greaterThanEqual(v, vec3(128.0))) / 127.0; }\n\
  if (m >= 4u) { vec2 h = c.rg * 2.0 - 1.0;\n\
    return vec3(h, sqrt(max(1.0 - dot(h, h), 0.0))); }\n\
  return c.rgb * 2.0 - 1.0;\n\
}\n\
vec2 sgn8(vec2 c) {\n\
  vec2 v = floor(c * 255.0 + 0.5);\n\
  return mix(v, v - 256.0, greaterThanEqual(v, vec2(128.0))) / 127.0;\n\
}\n\
vec4 samp3(uint s, vec3 uvw) {\n\
  uint ti = pc.tex[s] & 0xFFFFu, si = (pc.tex[s] >> 16) & 0x0FFFu;\n\
  return texture(sampler3D(uTex3D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uvw);\n\
}\n\
vec4 sampc(uint s, vec3 dir) {\n\
  if (dir == vec3(0.0)) return vec4(0.0, 0.0, 0.0, 1.0);\n\
  uint ti = pc.tex[s] & 0xFFFFu, si = (pc.tex[s] >> 16) & 0x0FFFu;\n\
  return texture(samplerCube(uTexCube[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), dir);\n\
}\n\
vec2 cube2d(vec3 d) {\n\
  vec3 a = abs(d);\n\
  if (a.x > a.y && a.x > a.z) return vec2(d.x > 0.0 ? -d.z : d.z, d.y) / a.x;\n\
  if (a.y > a.x && a.y > a.z) return vec2(d.x, d.y > 0.0 ? -d.z : d.z) / a.y;\n\
  return vec2(d.z > 0.0 ? d.x : -d.x, d.y) / a.z;\n\
}\n\
vec4 samp2(uint s, vec2 uv) {\n\
  uint ti = pc.tex[s] & 0xFFFFu, si = (pc.tex[s] >> 16) & 0x0FFFu;\n\
  return texture(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv);\n\
}\n\
vec4 shsamp(uint s, vec4 tc, bool p3, uint shw) {\n\
  uint fn = (shw >> 4) & 7u, fmt = (shw >> (8u + 2u * s)) & 3u;\n\
  if (fn == 0u || fn == 7u) return vec4(fn != 0u ? 1.0 : 0.0);\n\
  uint ti = pc.tex[s] & 0xFFFFu, si = (pc.tex[s] >> 16) & 0x0FFFu;\n\
  vec3 pq = nvproj(tc);\n\
  vec2 uv = rect(s, pq.xy);\n\
  vec2 sz = vec2(textureSize(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[0]), 0));\n\
  if ((pc.flags & (1u << s)) != 0u)\n\
    uv /= sz / ((pc.flags & (256u << s)) != 0u ? float(pc.flags >> 24) : 1.0);\n\
  float m = fmt == 1u ? 16777215.0 : fmt == 2u ? 65535.0 : fmt == 3u ? 511.9375 : 1.0;\n\
  float r = p3 ? clamp(pq.z, 0.0, m) : 0.0;\n\
  vec4 d = textureGather(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv) * m;\n\
  if (((shw >> (16u + s)) & 1u) != 0u)\n\
    d = floor(textureGather(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv, 3) * 255.0 + 0.5) * 65536.0 +\n\
        floor(textureGather(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv, 0) * 255.0 + 0.5) * 256.0 +\n\
        floor(textureGather(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv, 1) * 255.0 + 0.5);\n\
  bool hi = (fmt == 1u || fmt == 2u) && r >= m && pq.z < m * 1.000003814697265625;\n\
  vec4 dd = hi ? d - m : d, rr = vec4(hi ? -0.5 : r);\n\
  vec4 q = vec4(fn == 1u ? lessThan(dd, rr) : fn == 2u ? equal(dd, rr) : fn == 3u ? lessThanEqual(dd, rr) :\n\
                fn == 4u ? greaterThan(dd, rr) : fn == 5u ? notEqual(dd, rr) : greaterThanEqual(dd, rr));\n\
  vec2 f = fract(uv * sz - 0.5);\n\
  return vec4(mix(mix(q.w, q.z, f.x), mix(q.x, q.y, f.x), f.y));\n\
}\n\
bool ckey(vec4 t, uint key, uint mask) {\n\
  uvec4 c = uvec4(clamp(t, 0.0, 1.0) * 255.0 + 0.5);\n\
  return (((c.a << 24) | (c.r << 16) | (c.g << 8) | c.b) & mask) == (key & mask);\n\
}\n\
vec4 rC0, rC1, rFog, rV0, rV1, rT0, rT1, rT2, rT3, rR0, rR1, rVR, rEF;\n\
vec4 tR0, tR1, tR2, tR3;\n\
vec4 gT(uint i) { return i == 0u ? rT0 : i == 1u ? rT1 : i == 2u ? rT2 : rT3; }\n\
vec4 gTR(uint i) { return i == 0u ? tR0 : i == 1u ? tR1 : i == 2u ? tR2 : tR3; }\n\
float hb;\n\
float inm(uint i, float x) {\n\
  switch ((i >> 5) & 7u) {\n\
  case 0u: return max(x, 0.0);\n\
  case 1u: return 1.0 - clamp(x, 0.0, 1.0);\n\
  case 2u: return 2.0 * max(x, 0.0) - 1.0;\n\
  case 3u: return -2.0 * max(x, 0.0) + 1.0;\n\
  case 4u: return max(x, 0.0) - hb;\n\
  case 5u: return -max(x, 0.0) + hb;\n\
  case 6u: return x;\n\
  }\n\
  return -x;\n\
}\n\
vec4 grd(uint i, bool fin) {\n\
  switch (i & 15u) {\n\
  case 1u: return rC0;\n\
  case 2u: return rC1;\n\
  case 3u: return rFog;\n\
  case 4u: return rV0;\n\
  case 5u: return rV1;\n\
  case 8u: return rT0;\n\
  case 9u: return rT1;\n\
  case 10u: return rT2;\n\
  case 11u: return rT3;\n\
  case 12u: return rR0;\n\
  case 13u: return rR1;\n\
  case 14u: return fin ? rVR : vec4(0.0);\n\
  case 15u: return fin ? rEF : vec4(0.0);\n\
  }\n\
  return vec4(0.0);\n\
}\n\
vec3 inr(uint i, bool fin) {\n\
  vec4 g = grd(i, fin);\n\
  vec3 x = (i & 0x10u) != 0u ? g.aaa : g.rgb;\n\
  return vec3(inm(i, x.r), inm(i, x.g), inm(i, x.b));\n\
}\n\
float ina(uint i, bool fin) {\n\
  vec4 g = grd(i, fin);\n\
  return inm(i, (i & 0x10u) != 0u ? g.a : g.b);\n\
}\n\
vec3 outm(uint o, vec3 v) {\n\
  switch ((o >> 15) & 7u) {\n\
  case 1u: return v - hb;\n\
  case 2u: return v * 2.0;\n\
  case 3u: return (v - hb) * 2.0;\n\
  case 4u: return v * 4.0;\n\
  case 6u: return v * 0.5;\n\
  }\n\
  return v;\n\
}\n\
float outa(uint o, float v) { return outm(o, vec3(v)).x; }\n\
void wr3(uint d, vec3 v) {\n\
  switch (d & 15u) {\n\
  case 4u: rV0.rgb = v; break;\n\
  case 5u: rV1.rgb = v; break;\n\
  case 8u: rT0.rgb = v; break;\n\
  case 9u: rT1.rgb = v; break;\n\
  case 10u: rT2.rgb = v; break;\n\
  case 11u: rT3.rgb = v; break;\n\
  case 12u: rR0.rgb = v; break;\n\
  case 13u: rR1.rgb = v; break;\n\
  }\n\
}\n\
void wr1(uint d, float v) {\n\
  switch (d & 15u) {\n\
  case 4u: rV0.a = v; break;\n\
  case 5u: rV1.a = v; break;\n\
  case 8u: rT0.a = v; break;\n\
  case 9u: rT1.a = v; break;\n\
  case 10u: rT2.a = v; break;\n\
  case 11u: rT3.a = v; break;\n\
  case 12u: rR0.a = v; break;\n\
  case 13u: rR1.a = v; break;\n\
  }\n\
}\n";

const FS_MAIN_BEFORE_WBUF: &str = "\
void main() {\n\
  uint pf = cw(51u), cnt = cw(42u), tm = cw(43u), cmp = cw(46u), vb = pf >> 20, shw = cw(52u);\n\
  uint dm = cw(44u), itx = cw(45u), tsg = dm >> 16;\n\
  gVb = vb;\n\
  bool fl = (pf & 0x800u) != 0u;\n\
  vec4 v0 = fl ? vDiffuseF : vDiffuse, v1 = fl ? vSpecularF : vSpecular;\n\
  if ((pf & 0x10000u) != 0u && !gl_FrontFacing) {\n\
    v0 = fl ? vBack0F : vBack0;\n\
    v1 = fl ? vBack1F : vBack1;\n\
  }\n";

const FS_MAIN_AFTER_WBUF: &str = "\
  uint fm = (pf >> 4) & 15u;\n\
  float fd = (pf & 0x100u) != 0u ? abs(vFog) : vFog;\n\
  float fogf = 1.0;\n\
  if (fm == 1u) fogf = isnan(vFog) ? 1.0 : clamp(vFog, 0.0, 1.0);\n\
  else if (fm == 2u) fogf = exp(-fd * pc.fog.z);\n\
  else if (fm == 3u) { float e = fd * pc.fog.z; fogf = exp(-e * e); }\n\
  else if (fm >= 4u) fogf = (pc.fog.y - fd) / (pc.fog.y - pc.fog.x);\n\
  if (fm >= 2u) fogf = NOFOG ? 1.0 : clamp(fogf, 0.0, 1.0);\n\
  vec4 outc = vec4(0.0);\n\
  bool kill = false;\n\
#if UB_2D\n\
  quad2d();\n\
  vec2 sz = (gD - gC) / float((pc.flags >> 16) & 255u);\n\
  gBig = pc.tfactor != 0u && sz.x * sz.y > 76800.0;\n\
  vec4 c0 = vec4(0.0), c1 = vec4(0.0), c2 = vec4(0.0), c3 = vec4(0.0);\n\
  bvec4 x = bvec4(false);\n\
  [[dont_unroll]] for (uint pl = 0u; pl < 4u; pl++) {\n\
  if (((pl & 1u) != 0u && !gOn.x) || ((pl & 2u) != 0u && !gOn.y)) continue;\n\
  kill = false;\n\
#endif\n\
  uint sgm = 0u;\n\
  float dt1 = 0.0, dt2 = 0.0, dt3 = 0.0;\n\
  rT0 = rT1 = rT2 = rT3 = tR0 = tR1 = tR2 = tR3 = vec4(0.0, 0.0, 0.0, 1.0);\n\
  [[dont_unroll]] for (uint s = 0u; s < 4u; s++) {\n\
    uint m = (tm >> (5u * s)) & 31u;\n\
    vec4 tc = s == 0u ? vTex0i : s == 1u ? vTex1i : s == 2u ? vTex2i : vTex3i;\n\
#if UB_PSPRITE\n\
    if (s == 3u) tc = vec4(gl_PointCoord, 1.0, 1.0);\n\
#endif\n\
    vec4 t = vec4(0.0, 0.0, 0.0, 1.0);\n\
    bool tk = ((cmp >> (16u + s)) & 1u) != 0u, vol = ((vb >> s) & 1u) != 0u, sh = ((shw >> s) & 1u) != 0u;\n\
    bool shp = sh && (m == 1u || m == 2u);\n\
    vec2 nd = ndir(s, tc);\n\
#if UB_2D\n\
    gQ = m == 1u && !vol && !tk && !sh;\n\
    if (gQ) flat2d(s, tc); else tc = unsnap(tc);\n\
    vec3 pj = nvproj(tc);\n\
    if (gQ) pj.xy = at2d(s, pl);\n\
#else\n\
    vec3 pj = nvproj(tc);\n\
#endif\n\
    uint ins = s == 3u ? (itx >> 20) & 3u : s == 2u ? (itx >> 16) & 1u : 0u;\n\
#if UB_FULL\n\
    if (s != 0u && (m == 17u || (m >= 9u && m <= 14u) || m == 18u)) {\n\
      float dv = dot(tc.xyz, dmap((dm >> (4u * (s - 1u))) & 7u, gTR(ins)));\n\
      if (s == 1u) dt1 = dv; else if (s == 2u) dt2 = dv; else dt3 = dv;\n\
    }\n\
    if (s == 2u && m == 11u) {\n\
#if UB_PSPRITE\n\
      vec3 t3 = vec3(gl_PointCoord, 1.0);\n\
#else\n\
      vec3 t3 = vTex3i.xyz;\n\
#endif\n\
      dt3 = dot(t3, dmap((dm >> 8) & 7u, gTR((itx >> 20) & 3u)));\n\
    }\n\
    if (shp) t = shsamp(s, tc, m == 2u, shw); else\n\
#endif\n\
    if (m == 1u && tk) { vec2 q = pj.xy; t = sampc(s, normalize(vec3(1.0, q.y, -q.x))); }\n\
    else if (m == 1u) t = vol ? samp3(s, vec3(pj.xy, 0.0)) : samp(s, pj.xy, nd);\n\
    else if (m == 2u) t = samp3(s, pj);\n\
    else if (m == 3u) t = tk ? samp2(s, cube2d(tc.xyz)) : sampc(s, tc.xyz);\n\
    else if (m == 4u) t = clamp(tc, 0.0, 1.0);\n\
    else if (m == 5u) {\n\
      t = vec4(0.0);\n\
      bvec4 ge = notEqual(uvec4(cmp >> (4u * s)) & uvec4(1u, 2u, 4u, 8u), uvec4(0u));\n\
      if (any(equal(ge, greaterThanEqual(tc, vec4(0.0))))) kill = true;\n\
    }\n\
#if UB_FULL\n\
    else if (m == 6u || m == 7u) {\n\
      uint mi = ((sgm >> ins) & 1u) != 0u ? (tsg >> (4u * ins)) & 12u : 0u;\n\
      vec4 ti = gT(ins), tri = gTR(ins);\n\
      vec2 bi = mi == 12u ? ti.bg : sgn8(tri.bg);\n\
      uvec2 mt = s == 1u ? pc.bump.xy : s == 2u ? pc.bump.zw : pc.bump3;\n\
      vec2 d = mat2(unpackHalf2x16(mt.x), unpackHalf2x16(mt.y)) * bi;\n\
      t = vol ? samp3(s, vec3(tc.xy + d, tc.z)) : samp(s, tc.xy + d, nd);\n\
      if (m == 7u) {\n\
        vec2 l = unpackHalf2x16(pc.bumpl[s - 1u]);\n\
        t.rgb *= clamp(l.x * tri.r + l.y, 0.0, 1.0);\n\
      }\n\
    }\n\
    else if (m == 9u) t = samp(s, s == 2u ? vec2(dt1, dt2) : vec2(dt2, dt3), nd);\n\
    else if (m == 11u || m == 14u) {\n\
      vec3 nv = vec3(dt1, dt2, dt3);\n\
      t = tk ? samp2(s, cube2d(nv)) : sampc(s, nv);\n\
    } else if (m == 12u || m == 18u) {\n\
      vec3 nv = vec3(dt1, dt2, dt3), e = vec3(vTex1i.w, vTex2i.w, UB_PSPRITE == 0 ? vTex3i.w : 1.0);\n\
      vec3 rv = 2.0 * nv * dot(nv, e) / max(dot(nv, nv), 1e-8) - e;\n\
      t = tk ? samp2(s, cube2d(rv)) : sampc(s, rv);\n\
    } else if (m == 13u) t = tk ? samp(s, vec2(dt1, dt2), nd) : samp3(s, vec3(dt1, dt2, dt3));\n\
    else if (m == 15u || m == 16u) {\n\
      vec4 ti = gTR(ins);\n\
      uint xi = pc.tex[s] & 0xFFFFu, xs = (pc.tex[s] >> 16) & 0x0FFFu;\n\
      t = texture(sampler2D(uTex2D[nonuniformEXT(xi)], uSmp[nonuniformEXT(xs)]), m == 15u ? ti.ar : ti.gb);\n\
    } else if (m == 17u) t = vec4(0.0);\n\
    else if (m == 8u || m == 10u) t = samp(s, pj.xy, nd);\n\
#endif\n\
    vec4 tr = t;\n\
#if UB_FULL\n\
    uint sg = (tsg >> (4u * s)) & 15u;\n\
    if (sg != 0u && m != 0u && m != 4u && m != 5u && m != 17u && !shp) {\n\
      sgm |= 1u << s;\n\
      bvec4 mk = bvec4((sg & 2u) != 0u, (sg & 4u) != 0u, (sg & 8u) != 0u, (sg & 1u) != 0u);\n\
      if (((itx >> s) & 1u) != 0u) {\n\
        tr = mix(t, mod(floor(t * 255.0 + 0.5) + 128.0, 256.0) / 255.0, mk);\n\
        t = mix(t, clamp((t * 255.0 - 128.0) / 127.0, -1.0, 1.0), mk);\n\
      } else if (m == 1u && !vol) {\n\
        t = samps(s, pj.xy, t, mk, ((dm >> (12u + s)) & 1u) != 0u);\n\
      } else {\n\
        t = mix(t, sgn4(t), mk);\n\
      }\n\
    }\n\
#endif\n\
    if (s == 0u) tR0 = tr; else if (s == 1u) tR1 = tr; else if (s == 2u) tR2 = tr; else tR3 = tr;\n\
    if (m != 0u && m != 4u && m != 5u && m != 17u) {\n\
      if (((cmp >> (20u + s)) & 1u) != 0u) t.rgb = nvycc(t.rgb);\n\
      if (((pf >> (12u + s)) & 1u) != 0u && t.a == 0.0) kill = true;\n\
      uint ko = (tm >> (20u + 2u * s)) & 3u;\n\
      if (ko != 0u && ckey(t, cw(47u + s), ((tm >> (28u + s)) & 1u) != 0u ? 0x00FFFFFFu : 0xFFFFFFFFu)) {\n\
        if (ko == 1u) t.a = 0.0; else if (ko == 2u) t = vec4(0.0); else kill = true;\n\
      }\n\
    }\n\
    if (s == 0u) rT0 = t; else if (s == 1u) rT1 = t; else if (s == 2u) rT2 = t; else rT3 = t;\n\
  }\n\
#if !UB_2D\n\
  if (kill) discard;\n\
#endif\n\
  rFog = vec4(col(pc.fog_color).rgb, fogf); rV0 = v0; rV1 = v1;\n\
  rR0 = vec4(0.0, 0.0, 0.0, rT0.a); rR1 = vec4(0.0); rVR = vec4(0.0); rEF = vec4(0.0);\n\
  uint n = min(cnt & 0xFFu, 8u);\n\
  hb = 0.5;\n\
  if ((cnt & 0x100u) != 0u)\n\
    for (uint s = 0u; s < n; s++) if (((cw(16u + s) | cw(32u + s)) & 0x4000u) != 0u) hb = 128.0 / 255.0;\n\
  [[dont_unroll]] for (uint s = 0u; s < n; s++) {\n\
    uint ri = cw(8u + s), ro = cw(16u + s), ai = cw(24u + s), ao = cw(32u + s);\n\
    rC0 = col(pc.psc[(cnt & 0x1000u) != 0u ? s : 0u]);\n\
    rC1 = col(pc.psc[8u + ((cnt & 0x10000u) != 0u ? s : 0u)]);\n\
    vec3 A = inr(ri >> 24, false), B = inr(ri >> 16, false), C = inr(ri >> 8, false), D = inr(ri, false);\n\
    float Aa = ina(ai >> 24, false), Ba = ina(ai >> 16, false), Ca = ina(ai >> 8, false), Da = ina(ai, false);\n\
    bool mx = (cnt & 0x100u) != 0u ? rR0.a > 0.5 : (uint(rR0.a * 255.0) & 1u) == 1u;\n\
    vec3 ab = (ro & 0x2000u) != 0u ? vec3(dot(A, B)) : A * B;\n\
    vec3 cd = (ro & 0x1000u) != 0u ? vec3(dot(C, D)) : C * D;\n\
    vec3 ms = (ro & 0x4000u) != 0u ? (mx ? cd : ab) : ab + cd;\n\
    float aab = Aa * Ba, acd = Ca * Da, ams = (ao & 0x4000u) != 0u ? (mx ? acd : aab) : aab + acd;\n\
    ab = clamp(outm(ro, ab), -1.0, 1.0); cd = clamp(outm(ro, cd), -1.0, 1.0);\n\
    ms = clamp(outm(ro, ms), -1.0, 1.0);\n\
    aab = clamp(outa(ao, aab), -1.0, 1.0); acd = clamp(outa(ao, acd), -1.0, 1.0);\n\
    ams = clamp(outa(ao, ams), -1.0, 1.0);\n\
    wr3(ro >> 4, ab);\n\
    wr3(ro, cd);\n\
    wr3(ro >> 8, ms);\n\
    wr1(ao >> 4, aab);\n\
    wr1(ao, acd);\n\
    wr1(ao >> 8, ams);\n\
    if ((ro & 0x80000u) != 0u) wr1(ro >> 4, ab.b);\n\
    if ((ro & 0x40000u) != 0u) wr1(ro, cd.b);\n\
  }\n\
  uint fa = cw(40u), fe = cw(41u);\n\
  if (fa == 0u && fe == 0u) {\n\
    vec3 b = (pf & 0x400u) != 0u ? rV1.rgb + rR0.rgb : rR0.rgb;\n\
    outc = vec4(mix(rFog.rgb, clamp(b, 0.0, 1.0), fogf), clamp(rR0.a, 0.0, 1.0));\n\
  } else {\n\
    rC0 = col(pc.psc[16]); rC1 = col(pc.psc[17]);\n\
    vec3 E = clamp(inr(fe >> 24, false), 0.0, 1.0), F = clamp(inr(fe >> 16, false), 0.0, 1.0);\n\
    rEF = vec4(E * F, 0.0);\n\
    rVR = vec4(((fe & 0x40u) != 0u ? 1.0 - rV1.rgb : rV1.rgb) +\n\
               ((fe & 0x20u) != 0u ? 1.0 - rR0.rgb : rR0.rgb), 0.0);\n\
    if ((fe & 0x80u) != 0u) rVR = clamp(rVR, 0.0, 1.0);\n\
    vec3 A = clamp(inr(fa >> 24, true), 0.0, 1.0), B = clamp(inr(fa >> 16, true), 0.0, 1.0);\n\
    vec3 C = clamp(inr(fa >> 8, true), 0.0, 1.0), D = clamp(inr(fa, true), 0.0, 1.0);\n\
    float Gf = clamp(ina(fe >> 8, true), 0.0, 1.0);\n\
    outc = vec4(A * B + (1.0 - A) * C + D, Gf);\n\
  }\n\
  outc = clamp(outc, 0.0, 1.0);\n\
  if (((cmp >> 24) & 1u) != 0u) outc.rgb = clamp(nvrgb(outc.rgb), 0.0, 1.0);\n\
  if ((pf & 1u) != 0u) {\n\
    uint af = (pf >> 1) & 7u;\n\
    float a = floor(outc.a * 255.0 + 0.5), r = floor(pc.alpha_ref * 255.0 + 0.5);\n\
    bool ok = af == 1u ? a < r : af == 2u ? a == r : af == 3u ? a <= r : af == 4u ? a > r :\n\
              af == 5u ? a != r : af == 6u ? a >= r : af == 7u;\n\
    if (!ok) kill = true;\n\
  }\n\
#if UB_2D\n\
  if (pl == 0u) { c0 = c1 = c2 = c3 = outc; x = bvec4(kill); }\n\
  else if (pl == 1u) { c1 = outc; x.y = kill; }\n\
  else if (pl == 2u) { c2 = outc; x.z = kill; }\n\
  else { c3 = outc; x.w = kill; }\n\
  }\n\
  outc = gOn.x || gOn.y ? mix2d(cw(53u) >> 16, c0, c1, c2, c3, x) : c0;\n\
  kill = x.x;\n\
#endif\n\
  if (kill) discard;\n\
  oColor = (pf & 0x200u) != 0u ? outc.bgra : outc;\n\
  uint dth = cw(53u) & 255u, sbl = (cw(53u) >> 8) & 255u;\n\
  if (dth != 0u) oColor.rgb = nvdither(oColor.rgb, vec3(1.0 / 31.0, dth == 1u ? 1.0 / 63.0 : 1.0 / 31.0, 1.0 / 31.0));\n";

/// Generates GLSL 4.50 source for the uber fragment interpreter shader with an
/// explicit form mask ([`UBER_FULL`], [`UBER_PSPRITE`], [`UBER_2D`]).
#[must_use]
pub fn uber_gen_fs_with_form(set: u32, depth: u32, form: u32, opts: ShaderGenOpts) -> String {
    let wb = depth == UBER_WBUF;
    let u_vec4s = UBER_WORDS / 4;
    let nofog = if opts.fognan { FOGNAN_PS_GLSL } else { "isnan(fogf)" };
    let mut out = String::with_capacity(20480);
    let _ = write!(
        out,
        "#version 450\n\
         #define UB_FULL {}\n\
         #define UB_PSPRITE {}\n\
         #define UB_2D {}\n\
         #define UB_BORDER {}\n\
         #define UB_WHITE_AT {PSH_WHITE_AT}u\n\
         #define NOFOG {nofog}\n\
         #extension GL_EXT_nonuniform_qualifier : require\n\
         #extension GL_EXT_control_flow_attributes : enable\n\
         {}\
         layout(set = {set}, binding = 0, std140) uniform UberCfg {{ uvec4 u[{u_vec4s}]; }};\n\
         layout(set = 0, binding = 0) uniform texture2D uTex2D[];\n\
         layout(set = 0, binding = 1) uniform sampler uSmp[];\n\
         layout(set = 0, binding = 2) uniform textureCube uTexCube[];\n\
         layout(set = 0, binding = 3) uniform texture3D uTex3D[];\n\
         layout(location = 0) in vec4 vDiffuse;\n\
         layout(location = 1) in vec4 vSpecular;\n\
         layout(location = 2) in vec4 vTex0i;\n\
         layout(location = 3) in vec4 vTex1i;\n\
         layout(location = 4) in vec4 vTex2i;\n\
         layout(location = 5) in vec4 vTex3i;\n\
         layout(location = 6) in float vFog;\n\
         layout(location = 7) in vec4 vBack0;\n\
         layout(location = 8) in vec4 vBack1;\n\
         layout(location = 18) flat in vec4 vDiffuseF;\n\
         layout(location = 19) flat in vec4 vSpecularF;\n\
         layout(location = 20) flat in vec4 vBack0F;\n\
         layout(location = 21) flat in vec4 vBack1F;\n",
        form & 1,
        (form >> 1) & 1,
        (form >> 2) & 1,
        u32::from(opts.border_two),
        push_glsl(opts.push_ssbo),
    );
    if wb {
        out.push_str(WBUF_IN_GLSL);
    }
    out.push_str("layout(location = 0) out vec4 oColor;\n");
    out.push_str(DITHER_GLSL);
    out.push_str(YUV_GLSL);
    out.push_str(FS_HELPERS);
    out.push_str(NVPROJ_GLSL);
    out.push_str(NVRECT_GLSL);
    if (form & UBER_2D) != 0 {
        out.push_str(&two_d1_glsl());
        out.push_str("bool gQ;\n");
    }
    out.push_str("vec2 ndir(uint s, vec4 t) {\n");
    out.push_str(NEAREST_WAY_GLSL);
    out.push_str("}\n");
    out.push_str(FS_SAMPLERS_AND_COMBINERS);
    out.push_str(FS_MAIN_BEFORE_WBUF);
    if wb {
        out.push_str(WBUF_CALC_GLSL);
    }
    out.push_str(FS_MAIN_AFTER_WBUF);
    out.push_str("  if (sbl >= 5u) {\n");
    out.push_str(&fade_glsl("int(sbl)"));
    out.push_str(
        "  } else if (sbl >= 3u) {\n\
         \x20   ivec4 sv = ivec4(floor(clamp(oColor, 0.0, 1.0) * 255.0 + 0.5));\n\
         \x20   sv -= 256 * (sv >> 7);\n\
         \x20   oColor = vec4(max(sbl == 3u ? sv : -sv, ivec4(0))) / 255.0;\n\
         \x20 }\n",
    );
    if wb {
        out.push_str(WBUF_STORE_GLSL);
    } else if depth == UBER_ZCUT {
        out.push_str(
            "  { float zo = uintBitsToFloat(pc.psc[18]) + uintBitsToFloat(pc.psc[19]) *\n\
             \x20       max(abs(dFdx(gl_FragCoord.z)), abs(dFdy(gl_FragCoord.z))) * 16777215.0;\n",
        );
        out.push_str(&d24_cut_glsl("zo"));
        out.push_str("  }\n");
    }
    out.push_str("}\n");

    let mut out = if opts.fixed_slots { glsl_fixed_slots(&out) } else { out };
    if opts.lod_bias
        && let Some(rewritten) = glsl_lod_bias(&out)
    {
        out = rewritten;
    }
    out
}

/// Generates GLSL 4.50 source for the uber fragment interpreter shader.
#[must_use]
pub fn uber_gen_fs(cfg: &UberFsCfg) -> String {
    let form = if cfg.full { UBER_FULL } else { 0 };
    uber_gen_fs_with_form(cfg.set, cfg.depth, form, cfg.opts)
}

/// Generates a minimal empty fragment shader for draws that drop no pixels,
/// write no color, and use rasterizer depth (depth-only / shadow-volume passes).
#[must_use]
pub fn uber_gen_fs_empty(opts: ShaderGenOpts) -> String {
    format!(
        "#version 450\n{}\
         layout(location = 0) out vec4 oColor;\n\
         void main() {{\n  oColor = vec4(1.0);\n}}\n",
        push_glsl(opts.push_ssbo)
    )
}

/// Returns the uber fragment depth variant ([`UBER_Z`], [`UBER_ZCUT`], or
/// [`UBER_WBUF`]) for `key`.
#[inline]
#[must_use]
pub const fn uber_fs_depth(key: &PshKey) -> u32 {
    if key.wbuf != 0 {
        UBER_WBUF
    } else if (key.vol & PSH_ZCUT) != 0 {
        UBER_ZCUT
    } else {
        UBER_Z
    }
}

/// Returns the uber fragment form bitmask ([`UBER_FULL`], [`UBER_PSPRITE`],
/// [`UBER_2D`]) for `key`.
#[inline]
#[must_use]
pub const fn uber_fs_form(key: &PshKey) -> u32 {
    (if uber_fs_full(key) { UBER_FULL } else { 0 })
        | if key.point_sprite != 0 {
            UBER_PSPRITE
        } else if key.two_d != 0 {
            UBER_2D
        } else {
            0
        }
}

/// Returns `true` when `key` may discard pixels (alpha test, clip plane,
/// per-stage alpha kill, or color-key kill).
#[must_use]
pub const fn uber_ps_drops(key: &PshKey) -> bool {
    if key.alpha_test != 0 {
        return true;
    }
    let mut s = 0u32;
    while s < 4 {
        let m = (key.tex_modes >> (5 * s)) & 0x1F;
        if m == PST_CLIPPLANE
            || ((((key.alpha_kill >> s) & 1) != 0 || key.ckey_op(s) == 3)
                && m != PST_NONE
                && m != PST_PASSTHRU
                && m != PST_DOTPRODUCT)
        {
            return true;
        }
        s += 1;
    }
    false
}

/// Returns `true` when `key` requires the full uber fragment variant (signed
/// channels, shadow buffers, bump-env, dot-product, or dependent stages).
#[must_use]
pub const fn uber_fs_full(key: &PshKey) -> bool {
    if key.tsign() != 0 {
        return true;
    }
    let mut s = 0u32;
    while s < 4 {
        let m = (key.tex_modes >> (5 * s)) & 0x1F;
        if m >= PST_BUMPENVMAP
            || (((key.shadow >> s) & 1) != 0 && (m == PST_PROJECT2D || m == PST_PROJECT3D))
        {
            return true;
        }
        s += 1;
    }
    false
}

/// Returns `true` if `tokens` and `key` are supported by the uber vertex
/// program interpreter.
#[must_use]
pub fn uber_vs_ok(key: &VshKey, tokens: &[[u32; 4]], opts: ShaderGenOpts) -> bool {
    if tokens.is_empty() || ffhw_is(tokens) || (key.zclamp != 0 && opts.zclamp) {
        return false;
    }
    tokens.iter().take(VSH_MAX_SLOTS).any(|t| (t[3] & 1) != 0)
}

/// Returns `true` if `tokens` and `key` are supported by the uber hardware
/// fixed-function vertex interpreter.
#[must_use]
pub fn uber_ff_ok(key: &VshKey, tokens: &[[u32; 4]], opts: ShaderGenOpts) -> bool {
    ffhw_is(tokens) && !(key.zclamp != 0 && opts.zclamp)
}

/// Returns `true` if `key` is within the subset handled identically by the uber
/// fragment interpreter.
#[must_use]
pub const fn uber_ps_ok(key: &PshKey) -> bool {
    if (key.compare & !0x7FFF_FFFF) != 0 {
        return false;
    }
    if key.fbfetch != 0
        || key.sblend == 1
        || key.sblend == 2
        || key.wbuf > 1
        || key.debug != 0
        || key.fog > 4
        || (key.alpha_test != 0 && key.alpha_func >= 8)
    {
        return false;
    }
    let mut s = 0u32;
    while s < 4 {
        let m = (key.tex_modes >> (5 * s)) & 0x1F;
        if m > PST_DOT_RFLCT_SPEC_CONST
            || (m >= PST_BUMPENVMAP && s == 0)
            || (m == PST_DOT_ST && s < 2)
        {
            return false;
        }
        s += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::ff::FfhwKey;

    #[test]
    fn uber_packs_vsh_program_and_keys_correctly() {
        // Slot 0: MOV oT2.xyzw, v11 (final)
        let prog = [[0x0000_0000, 0x0020_161B, 0x0836_106C, 0x2070_F859]];
        let vk = VshKey { in_mask: 1 << 11, flat: 1, wbuf: 1, ..VshKey::default() };
        let pk = PshKey { tex_modes: PST_PROJECT2D, fog: 2, wbuf: 1, ..PshKey::default() };

        assert!(uber_vs_ok(&vk, &prog, ShaderGenOpts::default()));
        assert!(uber_ps_ok(&pk));
        assert_eq!(uber_fs_depth(&pk), 3);
        assert!(!uber_fs_full(&pk));

        let mut cfg = UberCfg::new();
        let nsteps = cfg.pack_vsh(&prog);
        assert_eq!(nsteps, 1);
        cfg.pack_keys(&vk, Some(&pk), nsteps as u32);

        assert_eq!(cfg.words[0], 1 << 11);
        assert_eq!(cfg.words[4], UBER_V_FLAT | UBER_V_WBUF);
        assert_eq!(cfg.words[5], 1);
        assert_eq!(cfg.words[43], PST_PROJECT2D);
        // Step 0 word 0: MAC = MOV (1), ILU = NOP (0)
        assert_eq!(cfg.words[UBER_STEPS_AT], 1);
    }

    #[test]
    fn uber_generates_vs_ff_vs_and_fs_shaders() {
        let vs_src = uber_gen_vs(&UberVsCfg {
            set: 4,
            fixed_function: false,
            opts: ShaderGenOpts::default(),
        });
        assert!(vs_src.starts_with("#version 450\n"));
        assert!(vs_src.contains("layout(set = 4, binding = 0, std140) uniform UberCfg"));
        assert!(vs_src.contains("gl_VertexIndex % 6"));

        let ff_src = uber_gen_vs(&UberVsCfg {
            set: 4,
            fixed_function: true,
            opts: ShaderGenOpts::default(),
        });
        assert!(ff_src.contains("GL_EXT_control_flow_attributes"));
        assert!(ff_src.contains("uint kb(uint i)"));

        let fs_src = uber_gen_fs(&UberFsCfg {
            set: 4,
            depth: 3,
            full: true,
            opts: ShaderGenOpts { fixed_slots: true, ..ShaderGenOpts::default() },
        });
        assert!(fs_src.contains("#define UB_FULL 1"));
        assert!(fs_src.contains("gl_FragDepth = wDepth;"));
        assert!(fs_src.contains("uTex2D[4];"));
        assert!(!fs_src.contains("nonuniformEXT"));

        // Verify FfhwKey packing and eligibility.
        let ff_tokens = FfhwKey::default().to_tokens();
        let vk = VshKey::default();
        assert!(uber_ff_ok(&vk, &ff_tokens, ShaderGenOpts::default()));
        assert!(!uber_vs_ok(&vk, &ff_tokens, ShaderGenOpts::default()));
        let mut cfg = UberCfg::new();
        assert!(cfg.pack_ffhw(&ff_tokens));
    }
}

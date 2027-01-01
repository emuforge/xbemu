//! NV2A programmable vertex shader (`xvs`) to GLSL 4.50 code generator.
//!
//! Decodes 128-bit NV2A transform microcode via [`crate::vsh_cpu::parse_step`]
//! and emits GLSL 4.50 implementing `NV_vertex_program1_1` plus NV2A-specific
//! arithmetic rules (`mulz`, `rcp4`, `rcc4`, `rsq4`, `exp4`, `log4`, `lit4`,
//! `r12 == oPos`, screen-space to clip-space epilogue, W-buffering, and
//! vertex fog carry-over).

use std::fmt::Write as _;

use crate::vsh_cpu::{
    Input, Opcode, Operation, Output, RegisterType, Swizzle, Writemask, parse_step,
};

use super::{
    ARL_OVER_GLSL, FOGNAN_VS_GLSL, NVDOT_GLSL, POINT_AA_GLSL, SNAP_OUT_GLSL, ShaderGenOpts,
    ZCLAMP_GLSL, ZW_NUDGE_GLSL, aa_corner_glsl, mulz_glsl, push_glsl, subpixel_glsl,
    texel_edge_glsl, zclip_glsl, zclip_inv_glsl, znorm_glsl, zrange_glsl,
};

/// Maximum number of instruction slots in an NV2A vertex program.
pub const VSH_MAX_SLOTS: usize = 136;
/// Number of `vec4` constant registers (`c[0..192]`) in the VSH uniform block.
pub const VSH_CONSTANTS: usize = 192;
/// Number of current-attribute fallback registers (`vcur[0..16]`) after `c[]`.
pub const VSH_CUR_REGS: usize = 16;

/// `VshUse::wdep` bit indicating `oPos.w` depends on `v0.w` (pre-transformed
/// `1 / rhw`).
pub const VSH_WDEP_V0W: u8 = 1;
/// `VshUse::wdep` bit indicating `oPos.w` depends on other vertex inputs or
/// untracked operations.
pub const VSH_WDEP_MORE: u8 = 2;

/// Vertex-program pipeline key describing attribute bindings and epilogue
/// switches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct VshKey {
    /// Bound vertex attribute registers (`v0`..`v15` in bits `0..16`). Bits
    /// `16..32` mark "3W" (`FLOAT2H`) attributes whose third fetched component
    /// maps to `w` with `z = 0`.
    pub in_mask: u32,
    /// Subset of `in_mask` fetched as signed integer `ivec4` (`S32K` shorts).
    pub int_mask: u16,
    /// Subset of `in_mask` fetched as packed `11:11:10` CMP (`uvec2`).
    pub cmp_mask: u16,
    /// Non-zero for flat-shaded color outputs (`D3DSHADE_FLAT`).
    pub flat: u8,
    /// Non-zero when specular is disabled (`oD1` and `oB1` forced to `(0, 0, 0, 1)`).
    pub spec_off: u8,
    /// Non-zero for W-buffering (emits `vW` and skips `z` clipping).
    pub wbuf: u8,
    /// Non-zero when depth testing is disabled (program `z` clips nothing).
    pub zfree: u8,
    /// Non-zero when a fog table mode is active (default fog is distance `0.0`
    /// instead of factor `1.0` when `oFog` is unwritten in wrapped shaders).
    pub fog_table: u8,
    /// Non-zero when depth clamping is requested on the pipeline.
    pub zclamp: u8,
    /// Subset of `in_mask` whose 3-component arrays are fetched with a
    /// 4-component host format and must force `w = 1.0`.
    pub w1_mask: u16,
}

/// Static register and constant usage summary of a vertex program returned by
/// [`vsh_uses`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct VshUse {
    /// Lowest static constant index read (`lo > hi` when no static constant is
    /// referenced).
    pub lo: u8,
    /// Highest static constant index read.
    pub hi: u8,
    /// `true` if any instruction indexes `c[]` relative to `A0`.
    pub rel: bool,
    /// Bitmask of vertex input registers (`v0`..`v15`) referenced.
    pub inputs: u16,
    /// Constant index `c[wpos]` dotted with `v0` to produce `oPos.w` (directly
    /// or via `MOV`), or `-1` otherwise.
    pub wpos: i16,
    /// `true` when `wpos` was formed by `DPH v0, c[wpos]` (treating `v0.w` as
    /// `1.0`, Halo menu text).
    pub wdph: bool,
    /// Dependency bits (`VSH_WDEP_*`) for `oPos.w` when `wpos < 0` (`0` means
    /// constants only).
    pub wdep: u8,
    /// `true` when `oPos.z` follows the XDK viewport transform pattern
    /// (`* c[58].z + c[59].z`).
    pub zvp: bool,
    /// `4 * constant + component` when `oPos.z` is a direct `MOV` of a static
    /// constant component (directly or through temporaries), or `-1` otherwise
    /// (Crash Twinsanity sky, Madden NFL 2002 shadows).
    pub zc: i16,
}

/// Shared NV2A vertex-program arithmetic helper library body in GLSL 4.50
/// (must follow [`mulz_glsl`] and [`NVDOT_GLSL`]).
pub const VSH_LIB_BODY_GLSL: &str = "\
vec4 dst4(vec4 a, vec4 b) { return vec4(1.0, mulz(a, b).y, a.z, b.w); }\n\
vec4 rcp4(float x) { return vec4(x == 0.0 ? uintBitsToFloat(0x7F800000u) : 1.0 / x); }\n\
vec4 rcc4(float x) {\n\
  float r = 1.0 / x;\n\
  float m = clamp(abs(r), uintBitsToFloat(0x1F800000u), uintBitsToFloat(0x5F800000u));\n\
  return vec4((r < 0.0 || (r == 0.0 && floatBitsToUint(r) != 0u)) ? -m : m);\n\
}\n\
vec4 rsq4(float x) {\n\
  float a = abs(x);\n\
  return vec4(a == 0.0 ? uintBitsToFloat(0x7F800000u) : inversesqrt(a));\n\
}\n\
vec4 exp4(float x) {\n\
  float f = floor(x);\n\
  return vec4(exp2(f), x - f, exp2(x), 1.0);\n\
}\n\
vec4 log4(float x) {\n\
  float a = abs(x);\n\
  if (a == 0.0) return vec4(-uintBitsToFloat(0x7F800000u), 1.0,\n\
                            -uintBitsToFloat(0x7F800000u), 1.0);\n\
  float e = floor(log2(a));\n\
  return vec4(e, a / exp2(e), log2(a), 1.0);\n\
}\n\
vec4 lit4(vec4 s) {\n\
  float x = max(s.x, 0.0), y = max(s.y, 0.0);\n\
  float w = clamp(s.w, -127.9961, 127.9961);\n\
  return vec4(1.0, x, x > 0.0 ? exp2(w * log2(y)) : 0.0, 1.0);\n\
}\n";

/// Shared NV2A vertex-program arithmetic helper library in GLSL 4.50.
pub const VSH_LIB_GLSL: &str = "\
vec4 mulz(vec4 a, vec4 b) {\n\
  vec4 r = a * b;\n\
  vec4 z = vec4(equal(a, vec4(0.0))) + vec4(equal(b, vec4(0.0)));\n\
  return mix(r, vec4(0.0), greaterThan(z, vec4(0.0)));\n\
}\n\
vec4 dst4(vec4 a, vec4 b) { return vec4(1.0, mulz(a, b).y, a.z, b.w); }\n\
vec4 rcp4(float x) { return vec4(x == 0.0 ? uintBitsToFloat(0x7F800000u) : 1.0 / x); }\n\
vec4 rcc4(float x) {\n\
  float r = 1.0 / x;\n\
  float m = clamp(abs(r), uintBitsToFloat(0x1F800000u), uintBitsToFloat(0x5F800000u));\n\
  return vec4((r < 0.0 || (r == 0.0 && floatBitsToUint(r) != 0u)) ? -m : m);\n\
}\n\
vec4 rsq4(float x) {\n\
  float a = abs(x);\n\
  return vec4(a == 0.0 ? uintBitsToFloat(0x7F800000u) : inversesqrt(a));\n\
}\n\
vec4 exp4(float x) {\n\
  float f = floor(x);\n\
  return vec4(exp2(f), x - f, exp2(x), 1.0);\n\
}\n\
vec4 log4(float x) {\n\
  float a = abs(x);\n\
  if (a == 0.0) return vec4(-uintBitsToFloat(0x7F800000u), 1.0,\n\
                            -uintBitsToFloat(0x7F800000u), 1.0);\n\
  float e = floor(log2(a));\n\
  return vec4(e, a / exp2(e), log2(a), 1.0);\n\
}\n\
vec4 lit4(vec4 s) {\n\
  float x = max(s.x, 0.0), y = max(s.y, 0.0);\n\
  float w = clamp(s.w, -127.9961, 127.9961);\n\
  return vec4(1.0, x, x > 0.0 ? exp2(w * log2(y)) : 0.0, 1.0);\n\
}\n";

const OUT_REG_NAMES: [&str; 16] = [
    "oPos",
    "oUnused1",
    "oUnused2",
    "oD0",
    "oD1",
    "oFog",
    "oPts",
    "oB0",
    "oB1",
    "oT0",
    "oT1",
    "oT2",
    "oT3",
    "oUnused13",
    "oUnused14",
    "oUnused15",
];

const SWIZZLE_CHARS: [char; 4] = ['x', 'y', 'z', 'w'];

fn mask_string(m: Writemask) -> String {
    let mut s = String::with_capacity(4);
    if m.has_x() {
        s.push('x');
    }
    if m.has_y() {
        s.push('y');
    }
    if m.has_z() {
        s.push('z');
    }
    if m.has_w() {
        s.push('w');
    }
    s
}

fn write_input(out: &mut String, input: &Input) {
    let reg = match input.reg_type {
        RegisterType::Temporary => {
            if input.index == 12 {
                "oPos".to_owned()
            } else {
                format!("R{}", input.index)
            }
        }
        RegisterType::Input => format!("v{}", input.index & 15),
        RegisterType::Context => {
            if input.is_relative {
                format!("c[clamp(A0 + {}, 0, 191)]", input.index)
            } else {
                format!("c[{}]", input.index % 192)
            }
        }
        _ => "vec4(0.0)".to_owned(),
    };
    let neg = if input.is_negated { "-" } else { "" };
    let _ = write!(
        out,
        "{neg}{reg}.{}{}{}{}",
        SWIZZLE_CHARS[input.swizzle[0].index()],
        SWIZZLE_CHARS[input.swizzle[1].index()],
        SWIZZLE_CHARS[input.swizzle[2].index()],
        SWIZZLE_CHARS[input.swizzle[3].index()],
    );
}

fn write_op_expr(out: &mut String, op: &Operation, mulz_min: bool) {
    match op.opcode {
        Opcode::Mov | Opcode::Arl => write_input(out, &op.inputs[0]),
        Opcode::Mul => {
            out.push_str("mulz(");
            write_input(out, &op.inputs[0]);
            out.push_str(", ");
            write_input(out, &op.inputs[1]);
            out.push(')');
        }
        Opcode::Add => {
            out.push('(');
            write_input(out, &op.inputs[0]);
            out.push_str(" + ");
            write_input(out, &op.inputs[1]);
            out.push(')');
        }
        Opcode::Mad => {
            if mulz_min {
                out.push_str("(madz(");
                write_input(out, &op.inputs[0]);
                out.push_str(", ");
                write_input(out, &op.inputs[1]);
                out.push_str(", ");
                write_input(out, &op.inputs[2]);
                out.push_str("))");
            } else {
                out.push_str("(mulz(");
                write_input(out, &op.inputs[0]);
                out.push_str(", ");
                write_input(out, &op.inputs[1]);
                out.push_str(") + ");
                write_input(out, &op.inputs[2]);
                out.push(')');
            }
        }
        Opcode::Dp3 => {
            out.push_str("vec4(nvdot(vec4((");
            write_input(out, &op.inputs[0]);
            out.push_str(").xyz, 0.0), vec4((");
            write_input(out, &op.inputs[1]);
            out.push_str(").xyz, 0.0)))");
        }
        Opcode::Dp4 => {
            out.push_str("vec4(nvdot(");
            write_input(out, &op.inputs[0]);
            out.push_str(", ");
            write_input(out, &op.inputs[1]);
            out.push_str("))");
        }
        Opcode::Dph => {
            out.push_str("vec4(nvdot(vec4((");
            write_input(out, &op.inputs[0]);
            out.push_str(").xyz, 1.0), ");
            write_input(out, &op.inputs[1]);
            out.push_str("))");
        }
        Opcode::Dst => {
            out.push_str("dst4(");
            write_input(out, &op.inputs[0]);
            out.push_str(", ");
            write_input(out, &op.inputs[1]);
            out.push(')');
        }
        Opcode::Min => {
            out.push_str("min(");
            write_input(out, &op.inputs[0]);
            out.push_str(", ");
            write_input(out, &op.inputs[1]);
            out.push(')');
        }
        Opcode::Max => {
            out.push_str("max(");
            write_input(out, &op.inputs[0]);
            out.push_str(", ");
            write_input(out, &op.inputs[1]);
            out.push(')');
        }
        Opcode::Slt => {
            out.push_str("vec4(lessThan(");
            write_input(out, &op.inputs[0]);
            out.push_str(", ");
            write_input(out, &op.inputs[1]);
            out.push_str("))");
        }
        Opcode::Sge => {
            out.push_str("vec4(greaterThanEqual(");
            write_input(out, &op.inputs[0]);
            out.push_str(", ");
            write_input(out, &op.inputs[1]);
            out.push_str("))");
        }
        Opcode::Rcp => {
            out.push_str("rcp4((");
            write_input(out, &op.inputs[0]);
            out.push_str(").x)");
        }
        Opcode::Rcc => {
            out.push_str("rcc4((");
            write_input(out, &op.inputs[0]);
            out.push_str(").x)");
        }
        Opcode::Rsq => {
            out.push_str("rsq4((");
            write_input(out, &op.inputs[0]);
            out.push_str(").x)");
        }
        Opcode::Exp => {
            out.push_str("exp4((");
            write_input(out, &op.inputs[0]);
            out.push_str(").x)");
        }
        Opcode::Log => {
            out.push_str("log4((");
            write_input(out, &op.inputs[0]);
            out.push_str(").x)");
        }
        Opcode::Lit => {
            out.push_str("lit4(");
            write_input(out, &op.inputs[0]);
            out.push(')');
        }
        Opcode::Nop => out.push_str("vec4(0.0)"),
    }
}

fn write_output(out: &mut String, o: &Output, val: &str, fogw: &mut bool) {
    let m = mask_string(o.writemask);
    match o.reg_type {
        RegisterType::Temporary => {
            if !m.is_empty() {
                if o.index == 12 {
                    let _ = writeln!(out, "    oPos.{m} = {val}.{m};");
                } else {
                    let _ = writeln!(out, "    R{}.{m} = {val}.{m};", o.index % 12);
                }
            }
        }
        RegisterType::Output => {
            if !m.is_empty() && (o.index & 15) == 5 {
                // `oFog.x` takes the most significant masked component.
                *fogw = true;
                if let Some(last) = m.chars().last() {
                    let _ = writeln!(out, "    oFog.x = {val}.{last};");
                }
            } else if !m.is_empty() {
                let name = OUT_REG_NAMES[(o.index & 15) as usize];
                let _ = writeln!(out, "    {name}.{m} = {val}.{m};");
            }
        }
        RegisterType::Address => {
            // Add a 1/16384 bias so computed whole-number bone indices do not
            // round down while keeping small negative fractions intact (Ed, Edd n Eddy).
            let _ = writeln!(out, "    A0 = int(floor({val}.x + {ARL_OVER_GLSL}));");
        }
        _ => {}
    }
}

fn write_head(out: &mut String, k: &VshKey, opts: ShaderGenOpts) {
    let interp = if k.flat != 0 { "flat " } else { "" };
    let _ = write!(out, "#version 450\n{}", push_glsl(opts.push_ssbo));
    out.push_str(
        "layout(set = 1, binding = 0, std140) uniform VshConst { vec4 c[192]; vec4 vcur[16]; };\n\
         invariant gl_Position;\n",
    );
    for i in 0..16u32 {
        if (k.in_mask & (1u32 << i)) != 0 {
            let ty = if ((k.cmp_mask >> i) & 1) != 0 {
                "uvec2"
            } else if ((k.int_mask >> i) & 1) != 0 {
                "ivec4"
            } else {
                "vec4"
            };
            let _ = writeln!(out, "layout(location = {i}) in {ty} v{i}_in;");
        }
    }
    let _ = write!(
        out,
        "layout(location = 0) {interp}out vec4 vDiffuse;\n\
         layout(location = 1) {interp}out vec4 vSpecular;\n\
         layout(location = 2) out vec4 vTex0;\n\
         layout(location = 3) out vec4 vTex1;\n\
         layout(location = 4) out vec4 vTex2;\n\
         layout(location = 5) out vec4 vTex3;\n\
         layout(location = 6) out float vFog;\n\
         layout(location = 7) {interp}out vec4 vBack0;\n\
         layout(location = 8) {interp}out vec4 vBack1;\n"
    );
    out.push_str(SNAP_OUT_GLSL);
    if k.wbuf != 0 {
        out.push_str("layout(location = 9) out float vW;\n");
    }
    out.push_str(mulz_glsl(opts.mulz_min));
    out.push_str(NVDOT_GLSL);
    out.push_str(VSH_LIB_BODY_GLSL);
    out.push_str("void main() {\n  vSnap = vec2(0.0);\n  vKey = vec3(0.0);\n");

    for i in 0..16u32 {
        let bit = 1u32 << i;
        if (k.in_mask & bit) != 0 && ((k.cmp_mask >> i) & 1) != 0 {
            let _ = writeln!(
                out,
                "  int v{i}p = int(v{i}_in.x | (v{i}_in.y << 16u));\n\
                 \x20 vec4 v{i} = vec4(vec3(bitfieldExtract(v{i}p, 0, 11), \
                 bitfieldExtract(v{i}p, 11, 11), bitfieldExtract(v{i}p, 22, 10)) / \
                 vec3(1023.0, 1023.0, 511.0), 1.0);"
            );
        } else if (k.in_mask & bit) != 0 && ((k.w1_mask >> i) & 1) != 0 {
            let _ = writeln!(out, "  vec4 v{i} = vec4(vec3(v{i}_in.xyz), 1.0);");
        } else if (k.in_mask & bit) != 0 {
            let _ = writeln!(out, "  vec4 v{i} = vec4(v{i}_in);");
        } else {
            let _ = writeln!(out, "  vec4 v{i} = vcur[{i}];");
        }
    }
    for i in 0..16u32 {
        if (k.in_mask & (1u32 << i) & (k.in_mask >> 16)) != 0 {
            let _ = writeln!(out, "  v{i} = vec4(v{i}.xy, 0.0, v{i}.z);");
        }
    }

    out.push_str(
        "  int A0 = 0;\n\
         \x20 vec4 R0 = vec4(0.0), R1 = vec4(0.0), R2 = vec4(0.0), R3 = vec4(0.0);\n\
         \x20 vec4 R4 = vec4(0.0), R5 = vec4(0.0), R6 = vec4(0.0), R7 = vec4(0.0);\n\
         \x20 vec4 R8 = vec4(0.0), R9 = vec4(0.0), R10 = vec4(0.0), R11 = vec4(0.0);\n\
         \x20 vec4 oPos = vec4(0.0, 0.0, 0.0, 1.0), oD0 = vec4(0.0, 0.0, 0.0, 1.0);\n\
         \x20 vec4 oD1 = vec4(0.0, 0.0, 0.0, 1.0), oFog = vec4(0.0, 0.0, 0.0, 1.0);\n\
         \x20 vec4 oPts = vec4(0.0, 0.0, 0.0, 1.0), oB0 = vec4(0.0, 0.0, 0.0, 1.0);\n\
         \x20 vec4 oB1 = vec4(0.0, 0.0, 0.0, 1.0), oT0 = vec4(0.0, 0.0, 0.0, 1.0);\n\
         \x20 vec4 oT1 = vec4(0.0, 0.0, 0.0, 1.0), oT2 = vec4(0.0, 0.0, 0.0, 1.0);\n\
         \x20 vec4 oT3 = vec4(0.0, 0.0, 0.0, 1.0);\n\
         \x20 vec4 oUnused1, oUnused2, oUnused13, oUnused14, oUnused15;\n",
    );
}

fn write_tail(
    out: &mut String,
    k: &VshKey,
    fogw: bool,
    carry: bool,
    points: bool,
    opts: ShaderGenOpts,
) {
    let d1 = if k.spec_off != 0 { "vec4(0.0, 0.0, 0.0, 1.0)" } else { "clamp(oD1, 0.0, 1.0)" };
    let b1 = if k.spec_off != 0 { "vec4(0.0, 0.0, 0.0, 1.0)" } else { "clamp(oB1, 0.0, 1.0)" };
    let _ = write!(
        out,
        "  vDiffuse = clamp(oD0, 0.0, 1.0);\n\
         \x20 vSpecular = {d1};\n\
         \x20 vBack0 = clamp(oB0, 0.0, 1.0);\n\
         \x20 vBack1 = {b1};\n\
         \x20 vTex0 = oT0; vTex1 = oT1; vTex2 = oT2; vTex3 = oT3;\n"
    );
    if fogw {
        out.push_str("  vFog = oFog.x;\n");
    } else if carry {
        out.push_str("  { int m = gl_VertexIndex % 6; vFog = pc.mvp[m >> 2][m & 3]; }\n");
    } else {
        let _ = writeln!(out, "  vFog = {};", if k.fog_table != 0 { "0.0" } else { "1.0" });
    }
    if points {
        let _ = writeln!(
            out,
            "  gl_PointSize = clamp(oPts.x, 1.0, 63.875) * float(max((pc.flags >> 16) & 255u, 1u)) * {POINT_AA_GLSL};"
        );
    } else {
        out.push_str(
            "  gl_PointSize = max(oPts.x, 1.0) * float(max((pc.flags >> 16) & 255u, 1u));\n",
        );
    }
    out.push_str(
        "  float w = oPos.w;\n\
         \x20 if (w == 0.0) w = 1.0;\n\
         \x20 if (isinf(w)) w = w > 0.0 ? uintBitsToFloat(0x5F800000u) : uintBitsToFloat(0xDF800000u);\n\
         \x20 vec2 scr = oPos.xy;\n",
    );
    out.push_str(&subpixel_glsl("scr", "w"));
    out.push_str(&aa_corner_glsl("scr"));
    out.push_str(&texel_edge_glsl("scr"));
    out.push_str("  vec2 ndc = scr * pc.vp + vec2(-1.0, 1.0);\n");
    if k.wbuf == 0 && k.zfree == 0 {
        out.push_str(&znorm_glsl("oPos.z", "zN"));
        out.push_str(&zrange_glsl("zN"));
        if opts.zinv {
            out.push_str(&zclip_inv_glsl("zN", "w", "zC"));
        } else {
            out.push_str(&zclip_glsl("zN", "w", "zC"));
        }
    }
    let _ = writeln!(
        out,
        "  gl_Position = vec4(ndc * w, {}, w);",
        if k.wbuf != 0 || k.zfree != 0 { "0.0" } else { "zC" }
    );
    if k.zclamp != 0 && opts.zclamp {
        out.push_str(ZCLAMP_GLSL);
    }
    if opts.fognan {
        out.push_str(FOGNAN_VS_GLSL);
    }
    if opts.zw_nudge {
        out.push_str(ZW_NUDGE_GLSL);
    }
    if k.wbuf != 0 {
        out.push_str("  vW = w;\n");
    }
    out.push_str("}\n");
}

// ---- Static constant / input / perspective analysis (vsh_uses) ----

const fn op_input_count(op: Opcode) -> usize {
    match op {
        Opcode::Mov
        | Opcode::Arl
        | Opcode::Rcp
        | Opcode::Rcc
        | Opcode::Rsq
        | Opcode::Exp
        | Opcode::Log
        | Opcode::Lit => 1,
        Opcode::Mul
        | Opcode::Add
        | Opcode::Dp3
        | Opcode::Dp4
        | Opcode::Dph
        | Opcode::Dst
        | Opcode::Min
        | Opcode::Max
        | Opcode::Slt
        | Opcode::Sge => 2,
        Opcode::Mad => 3,
        Opcode::Nop => 0,
    }
}

fn record_op_uses(op: &Operation, u: &mut VshUse, any: &mut bool) {
    let n = op_input_count(op.opcode);
    for input in &op.inputs[..n] {
        match input.reg_type {
            RegisterType::Context => {
                if input.is_relative {
                    u.rel = true;
                    continue;
                }
                let ix = (input.index % 192) as u8;
                if !*any {
                    u.lo = ix;
                    u.hi = ix;
                    *any = true;
                } else {
                    u.lo = u.lo.min(ix);
                    u.hi = u.hi.max(ix);
                }
            }
            RegisterType::Input => {
                u.inputs |= 1u16 << (input.index & 15);
            }
            _ => {}
        }
    }
}

fn is_identity_swizzle(input: &Input) -> bool {
    input.swizzle == [Swizzle::X, Swizzle::Y, Swizzle::Z, Swizzle::W]
        && !input.is_negated
        && !(input.reg_type == RegisterType::Context && input.is_relative)
}

#[derive(Clone, Copy)]
struct WKind {
    dep: u8,
    dp4: i16,
    dph: bool,
}

const WMORE: WKind = WKind { dep: VSH_WDEP_MORE, dp4: -1, dph: false };

fn wk_in(input: &Input, c: usize, t: &[[WKind; 4]; 13], keep_dp4: bool) -> WKind {
    let s = input.swizzle[c].index();
    match input.reg_type {
        RegisterType::Context => WKind { dep: 0, dp4: -1, dph: false },
        RegisterType::Input => WKind {
            dep: if input.index == 0 && s == Swizzle::W.index() {
                VSH_WDEP_V0W
            } else {
                VSH_WDEP_MORE
            },
            dp4: -1,
            dph: false,
        },
        RegisterType::Temporary => {
            if input.index <= 12 {
                let k = t[input.index as usize][s];
                if k.dp4 >= 0 && !keep_dp4 {
                    WKind { dep: VSH_WDEP_V0W | VSH_WDEP_MORE, dp4: -1, dph: false }
                } else {
                    k
                }
            } else {
                WMORE
            }
        }
        _ => WMORE,
    }
}

fn wk_op(op: &Operation, c: usize, t: &[[WKind; 4]; 13]) -> WKind {
    let a = &op.inputs[0];
    let b = &op.inputs[1];
    let mut r = WKind { dep: 0, dp4: -1, dph: false };
    match op.opcode {
        Opcode::Mov => wk_in(a, c, t, true),
        Opcode::Dp4 => {
            let (p, q) = if a.reg_type == RegisterType::Context { (b, a) } else { (a, b) };
            if p.reg_type == RegisterType::Input
                && p.index == 0
                && is_identity_swizzle(p)
                && q.reg_type == RegisterType::Context
                && is_identity_swizzle(q)
            {
                return WKind { dep: 0, dp4: (q.index % 192) as i16, dph: false };
            }
            for i in 0..4 {
                r.dep |= wk_in(a, i, t, false).dep;
                r.dep |= wk_in(b, i, t, false).dep;
            }
            r
        }
        Opcode::Dp3 | Opcode::Dph => {
            // `DPH v0, c[i]` behaves like `DP4` with `v0.w == 1` (Halo menu text).
            if op.opcode == Opcode::Dph
                && a.reg_type == RegisterType::Input
                && a.index == 0
                && is_identity_swizzle(a)
                && b.reg_type == RegisterType::Context
                && is_identity_swizzle(b)
            {
                return WKind { dep: 0, dp4: (b.index % 192) as i16, dph: true };
            }
            for i in 0..3 {
                r.dep |= wk_in(a, i, t, false).dep;
                r.dep |= wk_in(b, i, t, false).dep;
            }
            if op.opcode == Opcode::Dph {
                r.dep |= wk_in(b, 3, t, false).dep;
            }
            r
        }
        Opcode::Mul | Opcode::Add | Opcode::Min | Opcode::Max | Opcode::Slt | Opcode::Sge => {
            r.dep |= wk_in(a, c, t, false).dep;
            r.dep |= wk_in(b, c, t, false).dep;
            r
        }
        Opcode::Mad => {
            r.dep |= wk_in(a, c, t, false).dep;
            r.dep |= wk_in(b, c, t, false).dep;
            r.dep |= wk_in(&op.inputs[2], c, t, false).dep;
            r
        }
        Opcode::Rcp | Opcode::Rcc | Opcode::Rsq | Opcode::Exp | Opcode::Log => {
            WKind { dep: wk_in(a, 0, t, false).dep, dp4: -1, dph: false }
        }
        _ => WMORE,
    }
}

fn wk_write(op: &Operation, v: &[WKind; 4], t: &mut [[WKind; 4]; 13]) {
    for out in &op.outputs {
        let r = if out.reg_type == RegisterType::Temporary && out.index <= 12 {
            out.index as usize
        } else if out.reg_type == RegisterType::Output && (out.index & 15) == 0 {
            12
        } else {
            continue;
        };
        let mask = out.writemask.bits();
        for c in 0..4usize {
            if (mask & (8u8 >> c)) != 0 {
                t[r][c] = v[c];
            }
        }
    }
}

const ZK_OTHER: u8 = 0;
const ZK_Z58: u8 = 1;
const ZK_C59: u8 = 2;

fn zk_in(input: &Input, c: usize, t: &[[u8; 4]; 13]) -> u8 {
    let s = input.swizzle[c].index();
    if input.reg_type == RegisterType::Context && !input.is_relative && s == 2 {
        return if input.index == 58 {
            ZK_Z58
        } else if input.index == 59 && !input.is_negated {
            ZK_C59
        } else {
            ZK_OTHER
        };
    }
    if input.reg_type == RegisterType::Temporary && input.index <= 12 {
        if !input.is_negated {
            return t[input.index as usize][s];
        }
        return if t[input.index as usize][s] == ZK_Z58 { ZK_Z58 } else { ZK_OTHER };
    }
    ZK_OTHER
}

fn zk_op(op: &Operation, c: usize, t: &[[u8; 4]; 13]) -> u8 {
    let a = zk_in(&op.inputs[0], c, t);
    let b = zk_in(&op.inputs[1], c, t);
    match op.opcode {
        Opcode::Mov => a,
        Opcode::Mul => {
            if a == ZK_Z58 || b == ZK_Z58 {
                ZK_Z58
            } else {
                ZK_OTHER
            }
        }
        Opcode::Mad => {
            let k = zk_in(&op.inputs[2], c, t);
            if a == ZK_Z58 || b == ZK_Z58 {
                if k == ZK_C59 || k == ZK_Z58 { k } else { ZK_OTHER }
            } else {
                ZK_OTHER
            }
        }
        Opcode::Add => {
            if a == ZK_Z58 {
                if b == ZK_C59 || b == ZK_Z58 { b } else { ZK_OTHER }
            } else if b == ZK_Z58 && a == ZK_C59 {
                ZK_C59
            } else {
                ZK_OTHER
            }
        }
        _ => ZK_OTHER,
    }
}

fn zk_write(op: &Operation, v: &[u8; 4], t: &mut [[u8; 4]; 13]) {
    for out in &op.outputs {
        let r = if out.reg_type == RegisterType::Temporary && out.index <= 12 {
            out.index as usize
        } else if out.reg_type == RegisterType::Output && (out.index & 15) == 0 {
            12
        } else {
            continue;
        };
        let mask = out.writemask.bits();
        for c in 0..4usize {
            if (mask & (8u8 >> c)) != 0 {
                t[r][c] = v[c];
            }
        }
    }
}

fn zs_op(op: &Operation, c: usize, t: &[[i16; 4]; 13]) -> i16 {
    let input = &op.inputs[0];
    let s = input.swizzle[c].index();
    if op.opcode != Opcode::Mov || input.is_negated {
        return -1;
    }
    if input.reg_type == RegisterType::Context
        && !input.is_relative
        && (input.index as usize) < VSH_CONSTANTS
    {
        return (input.index as i16) * 4 + (s as i16);
    }
    if input.reg_type == RegisterType::Temporary && input.index <= 12 {
        return t[input.index as usize][s];
    }
    -1
}

fn zs_write(op: &Operation, v: &[i16; 4], t: &mut [[i16; 4]; 13]) {
    for out in &op.outputs {
        let r = if out.reg_type == RegisterType::Temporary && out.index <= 12 {
            out.index as usize
        } else if out.reg_type == RegisterType::Output && (out.index & 15) == 0 {
            12
        } else {
            continue;
        };
        let mask = out.writemask.bits();
        for c in 0..4usize {
            if (mask & (8u8 >> c)) != 0 {
                t[r][c] = v[c];
            }
        }
    }
}

/// Returns `true` if `tokens` writes back-facing colour outputs (`oB0` or
/// `oB1`) for two-sided lighting. Returns `false` if any slot fails to decode.
#[must_use]
pub fn vsh_writes_back(tokens: &[[u32; 4]]) -> bool {
    for token in tokens.iter().take(VSH_MAX_SLOTS) {
        let Ok(st) = parse_step(token) else {
            return false;
        };
        for op in [&st.mac, &st.ilu] {
            if op.opcode == Opcode::Nop {
                continue;
            }
            for o in &op.outputs {
                if o.reg_type == RegisterType::Output
                    && !o.writemask.is_empty()
                    && matches!(o.index & 15, 7 | 8)
                {
                    return true;
                }
            }
        }
        if st.is_final {
            break;
        }
    }
    false
}

/// Analyzes the constants, vertex inputs, `oPos.w` perspective dependence, and
/// viewport-depth pattern of a vertex program up to its final slot.
///
/// Returns `None` if any instruction fails to decode.
#[must_use]
pub fn vsh_uses(tokens: &[[u32; 4]]) -> Option<VshUse> {
    let mut any = false;
    let mut u = VshUse {
        lo: 1,
        hi: 0,
        rel: false,
        inputs: 0,
        wpos: -1,
        wdph: false,
        wdep: VSH_WDEP_MORE,
        zvp: false,
        zc: -1,
    };
    let mut t = [[WKind { dep: 0, dp4: -1, dph: false }; 4]; 13];
    let mut zt = [[ZK_OTHER; 4]; 13];
    let mut zs = [[-1i16; 4]; 13];

    for token in tokens.iter().take(VSH_MAX_SLOTS) {
        let st = parse_step(token).ok()?;
        let mut wm = [WMORE; 4];
        let mut wi = [WMORE; 4];
        let mut zm = [ZK_OTHER; 4];
        let zi = [ZK_OTHER; 4];
        let mut sm = [-1i16; 4];
        let mut si = [-1i16; 4];
        for c in 0..4 {
            if st.mac.opcode != Opcode::Nop {
                wm[c] = wk_op(&st.mac, c, &t);
                zm[c] = zk_op(&st.mac, c, &zt);
                sm[c] = zs_op(&st.mac, c, &zs);
            }
            if st.ilu.opcode != Opcode::Nop {
                wi[c] = wk_op(&st.ilu, c, &t);
                si[c] = zs_op(&st.ilu, c, &zs);
            }
        }
        if st.mac.opcode != Opcode::Nop {
            record_op_uses(&st.mac, &mut u, &mut any);
            wk_write(&st.mac, &wm, &mut t);
            zk_write(&st.mac, &zm, &mut zt);
            zs_write(&st.mac, &sm, &mut zs);
        }
        if st.ilu.opcode != Opcode::Nop {
            record_op_uses(&st.ilu, &mut u, &mut any);
            wk_write(&st.ilu, &wi, &mut t);
            zk_write(&st.ilu, &zi, &mut zt);
            zs_write(&st.ilu, &si, &mut zs);
        }
        if st.is_final {
            break;
        }
    }
    u.wpos = t[12][3].dp4;
    u.wdph = t[12][3].dp4 >= 0 && t[12][3].dph;
    u.wdep = if t[12][3].dp4 >= 0 { 0 } else { t[12][3].dep };
    u.zvp = zt[12][2] == ZK_C59;
    u.zc = zs[12][2];
    Some(u)
}

/// Generates GLSL 4.50 source for an NV2A vertex program (`tokens`), with
/// point-list sizing control `pts` (`< 0` for non-point primitives, `0` for
/// 1-pixel point default, `> 0` for `SET_POINT_SIZE` in `1/8` pixels).
#[must_use]
pub fn vsh_gen_vs_pts(
    tokens: &[[u32; 4]],
    key: &VshKey,
    pts: i32,
    opts: ShaderGenOpts,
) -> Option<String> {
    let mut out = String::with_capacity(8192);
    write_head(&mut out, key, opts);
    if pts > 0 {
        let _ = writeln!(out, "  oPts.x = {pts}.0 / 8.0;");
    }
    let mut is_final = false;
    let mut fogw = false;

    for (s, token) in tokens.iter().take(VSH_MAX_SLOTS).enumerate() {
        let st = parse_step(token).ok()?;
        is_final = st.is_final;
        let mac = st.mac.opcode != Opcode::Nop;
        let ilu = st.ilu.opcode != Opcode::Nop;
        if mac || ilu {
            let _ = writeln!(out, "  {{ /* slot {s} */");
            if mac {
                out.push_str("    vec4 m = ");
                write_op_expr(&mut out, &st.mac, opts.mulz_min);
                out.push_str(";\n");
            }
            if ilu {
                out.push_str("    vec4 i = ");
                write_op_expr(&mut out, &st.ilu, opts.mulz_min);
                out.push_str(";\n");
            }
            if mac {
                for o in &st.mac.outputs {
                    write_output(&mut out, o, "m", &mut fogw);
                }
            }
            if ilu {
                for o in &st.ilu.outputs {
                    write_output(&mut out, o, "i", &mut fogw);
                }
            }
            out.push_str("  }\n");
        }
        if is_final {
            break;
        }
    }
    if !is_final {
        return None;
    }
    write_tail(&mut out, key, fogw, true, pts >= 0, opts);
    Some(out)
}

/// Generates GLSL 4.50 source for an NV2A vertex program (`tokens`).
///
/// Stops at the first slot with `is_final` set. Returns `None` if any slot
/// fails to decode or no instruction has `is_final` set.
#[must_use]
pub fn vsh_gen_vs(tokens: &[[u32; 4]], key: &VshKey, opts: ShaderGenOpts) -> Option<String> {
    vsh_gen_vs_pts(tokens, key, -1, opts)
}

/// Wraps GLSL statements `body` in the standard NV2A vertex-program prologue
/// and epilogue with explicit point-list sizing control (`points`).
#[must_use]
pub fn vsh_gen_wrap_pts(
    key: &VshKey,
    body: &str,
    fogw: bool,
    points: bool,
    opts: ShaderGenOpts,
) -> String {
    let mut out = String::with_capacity(body.len() + 4096);
    write_head(&mut out, key, opts);
    out.push_str(body);
    write_tail(&mut out, key, fogw, false, points, opts);
    out
}

/// Wraps GLSL statements `body` in the standard NV2A vertex-program prologue
/// and epilogue (used by hardware fixed-function vertex shaders).
///
/// `fogw` indicates whether `body` assigns `oFog`.
#[must_use]
pub fn vsh_gen_wrap(key: &VshKey, body: &str, fogw: bool, opts: ShaderGenOpts) -> String {
    vsh_gen_wrap_pts(key, body, fogw, false, opts)
}

/// Reports whether a fog configuration is a table fog mode (distance-based)
/// rather than D3D's vertex fog encoding (`linear` with `start == 1.0` and
/// `end == 0.0`, where the fog coordinate is already the factor).
#[inline]
#[must_use]
pub fn vsh_fog_table(enable: bool, mode: u32, start: f32, end: f32) -> bool {
    let vertex = (mode & 3) == 3 && start == 1.0 && end == 0.0;
    enable && (mode & 3) != 0 && !vertex
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d3d_vertex_fog_is_not_a_fog_table() {
        // Linear, p0 1 and p1 1: the factor is the coordinate.
        assert!(!vsh_fog_table(true, 3, 1.0, 0.0));
        // Distance-based table modes (0x100 = _ABS).
        assert!(vsh_fog_table(true, 3, 10.0, 200.0));
        assert!(vsh_fog_table(true, 0x103, 0.0, 1.0));
        assert!(vsh_fog_table(true, 1, 1.0, 0.0));
        assert!(vsh_fog_table(true, 2, 1.0, 0.0));
        // Mode 0 or fog disabled.
        assert!(!vsh_fog_table(true, 0, 10.0, 200.0));
        assert!(!vsh_fog_table(false, 3, 10.0, 200.0));
    }

    #[test]
    fn vsh_gen_vs_emits_paired_instructions_and_fog_carry() {
        // Slot 0: DP4 oPos.z, v0, c[100]
        // Slot 1: MAD oPos.xyz, R12, R1.x, c[59] (final)
        let prog = [
            [0x0000_0000, 0x00EC_801B, 0x0836_186C, 0x2070_2800],
            [0x0000_0000, 0x0087_601B, 0xC400_286C, 0x3070_E801],
        ];
        let key = VshKey { in_mask: 0x0001, ..VshKey::default() };

        let uses = vsh_uses(&prog).unwrap();
        assert_eq!(uses.lo, 59);
        assert_eq!(uses.hi, 100);
        assert!(!uses.rel);
        assert_eq!(uses.inputs, 1);

        let src = vsh_gen_vs(&prog, &key, ShaderGenOpts::default()).unwrap();
        assert!(src.starts_with("#version 450\n"));
        assert!(src.contains("vec4(nvdot(v0.xyzw, c[100].xyzw))"));
        assert!(src.contains("oPos.z = m.z;"));
        assert!(src.contains("mulz(oPos.xyzw, R1.xxxx) + c[59].xyzw"));
        assert!(src.contains("gl_VertexIndex % 6"));
        assert!(src.contains("mulz(a, b).y"));

        let src_min =
            vsh_gen_vs(&prog, &key, ShaderGenOpts { mulz_min: true, ..ShaderGenOpts::default() })
                .unwrap();
        assert!(src_min.contains("madz(oPos.xyzw, R1.xxxx, c[59].xyzw)"));
    }

    #[test]
    fn vsh_gen_vs_rejects_programs_without_final_slot() {
        let prog = [[0x0000_0000, 0x00EC_801B, 0x0836_186C, 0x2070_2800]];
        assert!(vsh_gen_vs(&prog, &VshKey::default(), ShaderGenOpts::default()).is_none());
    }
}

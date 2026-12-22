//! NV2A pixel shader (texture shader stages + register combiners) to GLSL 4.50.
//!
//! Translates the 57-word `D3DPIXELSHADERDEF` / NV2A pixel-shader render-state
//! block into GLSL 4.50 covering all 4 texture shader stages (2D/3D/cube,
//! bump-environment, dot-product, reflection, dependent AR/GB, shadow PCF,
//! clip-plane, signed-channel filtering, alpha-kill, color-key, and
//! framebuffer fetch), up to 8 general register combiner stages, the final
//! combiner, fog, alpha test, signed blending, and W-buffer / D24 depth output.

use std::fmt::Write as _;

use super::{
    ALPHA_CMP_GLSL, FB_ZEQ, NVPROJ_GLSL, NVRECT_GLSL, ShaderGenOpts, UNSNAP_GLSL, WBUF_CALC_GLSL,
    WBUF_IN_GLSL, WBUF_STORE_GLSL, ZEQ_DECL_GLSL, glsl_fixed_slots, push_glsl, signed_blend_glsl,
    zeq_test_glsl,
};

// ---- D3DPIXELSHADERDEF / render-state block indices ----

/// Render-state base index for combiner alpha inputs (`[8]`).
pub const PS_ALPHA_IN: usize = 0;
/// Render-state index for final combiner inputs `A..D`.
pub const PS_FINAL_ABCD: usize = 8;
/// Render-state index for final combiner inputs `E..G` and flags.
pub const PS_FINAL_EFG: usize = 9;
/// Render-state base index for stage `C0` constants (`[8]`).
pub const PS_C0: usize = 10;
/// Render-state base index for stage `C1` constants (`[8]`).
pub const PS_C1: usize = 18;
/// Render-state base index for combiner alpha outputs (`[8]`).
pub const PS_ALPHA_OUT: usize = 26;
/// Render-state base index for combiner RGB inputs (`[8]`).
pub const PS_RGB_IN: usize = 34;
/// Render-state index for `PSCompareMode`.
pub const PS_COMPARE: usize = 42;
/// Render-state index for final combiner constant `C0`.
pub const PS_FINAL_C0: usize = 43;
/// Render-state index for final combiner constant `C1`.
pub const PS_FINAL_C1: usize = 44;
/// Render-state base index for combiner RGB outputs (`[8]`).
pub const PS_RGB_OUT: usize = 45;
/// Render-state index for `PSCombinerCount`.
pub const PS_COUNT: usize = 53;
/// Render-state index for `PSTextureModes`.
pub const PS_TEXMODES: usize = 54;
/// Render-state index for `PSDotMapping`.
pub const PS_DOTMAP: usize = 55;
/// Render-state index for `PSInputTexture`.
pub const PS_INPUTTEX: usize = 56;
/// Total number of words in the pixel-shader render-state block.
pub const PS_REGS: usize = 57;

// ---- PSTextureModes values ----

/// Texture stage disabled (reads opaque black `(0, 0, 0, 1)`).
pub const PST_NONE: u32 = 0;
/// Projective 2D texture fetch (`PROJECT2D`).
pub const PST_PROJECT2D: u32 = 1;
/// Projective 3D texture fetch (`PROJECT3D`).
pub const PST_PROJECT3D: u32 = 2;
/// Cubemap texture fetch (`CUBEMAP`).
pub const PST_CUBEMAP: u32 = 3;
/// Clamp and pass texture coordinates through as color (`PASSTHRU`).
pub const PST_PASSTHRU: u32 = 4;
/// Discard fragment if texture coordinates fail clip-plane sign tests.
pub const PST_CLIPPLANE: u32 = 5;
/// Bump-environment offset 2D/3D fetch (`BUMPENVMAP`).
pub const PST_BUMPENVMAP: u32 = 6;
/// Bump-environment offset fetch with luminance scale/offset (`BUMPENVMAP_LUM`).
pub const PST_BUMPENVMAP_LUM: u32 = 7;
/// BRDF texture mode (`BRDF`).
pub const PST_BRDF: u32 = 8;
/// Dot-product 2D lookup `(dot_{s-1}, dot_s)` (`DOT_ST`).
pub const PST_DOT_ST: u32 = 9;
/// Dot-product depth calculation (`DOT_ZW`).
pub const PST_DOT_ZW: u32 = 10;
/// Dot-product diffuse cubemap reflection lookup (`DOT_RFLCT_DIFF`).
pub const PST_DOT_RFLCT_DIFF: u32 = 11;
/// Dot-product specular cubemap reflection lookup (`DOT_RFLCT_SPEC`).
pub const PST_DOT_RFLCT_SPEC: u32 = 12;
/// Dot-product 3D volume lookup `(dot1, dot2, dot3)` (`DOT_STR_3D`).
pub const PST_DOT_STR_3D: u32 = 13;
/// Dot-product cubemap lookup `(dot1, dot2, dot3)` (`DOT_STR_CUBE`).
pub const PST_DOT_STR_CUBE: u32 = 14;
/// Dependent 2D lookup using input stage `.ar` (`DPNDNT_AR`).
pub const PST_DPNDNT_AR: u32 = 15;
/// Dependent 2D lookup using input stage `.gb` (`DPNDNT_GB`).
pub const PST_DPNDNT_GB: u32 = 16;
/// Intermediate dot product without texture fetch (`DOTPRODUCT`).
pub const PST_DOTPRODUCT: u32 = 17;
/// Dot-product specular reflection with constant eye vector (`DOT_RFLCT_SPEC_CONST`).
pub const PST_DOT_RFLCT_SPEC_CONST: u32 = 18;

// ---- PshKey::vol flag bits ----

/// `PshKey::vol` bit: clip one stage's linear texture coordinates via `pc.fog.w`.
pub const PSH_RECT: u8 = 0x10;
/// `PshKey::vol` bit: clip each stage's linear texture coordinates via `pc.scr[s]`.
pub const PSH_RECT4: u8 = 0x20;
/// `PshKey::vol` bit: quantize output depth to 24-bit integer depth steps.
pub const PSH_ZCUT: u8 = 0x40;

/// Encodes color-key mode bits for `stage` into the upper bits of
/// [`PshKey::tex_modes`].
#[inline]
#[must_use]
pub const fn psh_ckey_bits(stage: u32, op: u32, noalpha: bool) -> u32 {
    ((op & 3) << (20 + 2 * stage)) | ((if noalpha { 1 } else { 0 }) << (28 + stage))
}

/// Returns the mismatched-texture-kind bit for `stage` in [`PshKey::compare`].
#[inline]
#[must_use]
pub const fn psh_tkind_bit(stage: u32) -> u32 {
    1u32 << (16 + stage)
}

/// Complete NV2A pixel-shader pipeline key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PshKey {
    /// Combiner RGB input control words for stages 0..7.
    pub rgb_in: [u32; 8],
    /// Combiner RGB output control words for stages 0..7.
    pub rgb_out: [u32; 8],
    /// Combiner alpha input control words for stages 0..7.
    pub alpha_in: [u32; 8],
    /// Combiner alpha output control words for stages 0..7.
    pub alpha_out: [u32; 8],
    /// Final combiner `A..D` input control word.
    pub final_abcd: u32,
    /// Final combiner `E..G` input control word and flags.
    pub final_efg: u32,
    /// `PSCombinerCount` word (stage count, MUX mode, per-stage constant bits).
    pub count: u32,
    /// `PSTextureModes` word (bits `0..20`) plus color-key op/noalpha bits
    /// (`20..32`).
    pub tex_modes: u32,
    /// `PSDotMapping` word (bits `0..12`), point-sample signed bits (`12..16`),
    /// and per-stage signed-channel masks (`16..32`).
    pub dot_map: u32,
    /// `PSInputTexture` word (bits `16`, `20..22`) plus pre-flipped signed
    /// stage bits (`0..4`).
    pub input_tex: u32,
    /// `PSCompareMode` word (bits `0..16`) plus mismatched-texture-kind bits
    /// (`16..20`).
    pub compare: u32,
    /// Per-stage `SET_COLOR_KEY_COLOR` values (`A8R8G8B8`).
    pub ckey: [u32; 4],
    /// Non-zero when alpha test is enabled.
    pub alpha_test: u8,
    /// Alpha comparison function (`D3DCMP_* - 0x200`, `0..=7`).
    pub alpha_func: u8,
    /// Non-zero for flat-shaded vertex color inputs.
    pub flat: u8,
    /// Fog mode: `0` off, `1` vertex fog, `2` EXP, `3` EXP2, `4` LINEAR.
    pub fog: u8,
    /// Non-zero to take `abs(vFog)` for NV2A `_ABS` fog modes.
    pub fog_abs: u8,
    /// Diagnostic visualization mode (`0` = normal output, `1..=24` debug views).
    pub debug: u8,
    /// Non-zero when `POINTSPRITEENABLE` replaces stage 3 coordinates with
    /// `gl_PointCoord`.
    pub point_sprite: u8,
    /// Shadow buffer mask: bits `0..4` shadow stages, bits `4..7` shadow
    /// compare function (`D3DRS_SHADOWFUNC - 0x200`).
    pub shadow: u8,
    /// Shadow buffer depth range per stage (2 bits each: `1` D24, `2` D16,
    /// `3` float).
    pub shadow_fmt: u8,
    /// Non-zero when rendering to an 8-bit `B8` target (swizzles `.bgra`).
    pub out_bgra: u8,
    /// Per-stage `D3DTSS_ALPHAKILL` bitmask (bits `0..4`).
    pub alpha_kill: u8,
    /// Bits `0..4` volume-texture stages; bits `4..7` = `PSH_RECT`,
    /// `PSH_RECT4`, `PSH_ZCUT`.
    pub vol: u8,
    /// Non-zero for W-buffering (`gl_FragDepth = wDepth`).
    pub wbuf: u8,
    /// Bits `0..4` framebuffer-fetch stages (`uFb`), plus `FB_ZEQ*` bits.
    pub fbfetch: u8,
    /// Non-zero to add `v1` in D3D's default final combiner.
    pub specular: u8,
    /// Signed blend emulation: `0` off, `1` `ADDSIGNED`, `2` `REVSUBTRACTSIGNED`.
    pub sblend: u8,
    /// Non-zero for 2D draws at resolution scale `> 1` (enables `unsnap`/`snap2d`).
    pub two_d: u8,
    /// Ordered dithering for 16-bit targets: `0` off, `1` R5G6B5, `2` 555.
    pub dither: u8,
}

impl PshKey {
    /// Builds a [`PshKey`] from the 57-word pixel-shader render-state block,
    /// zeroing inactive combiner stages past `PSCombinerCount & 0xFF`.
    #[must_use]
    pub fn from_regs(rs: &[u32; PS_REGS]) -> Self {
        let mut k = Self::default();
        let n = ((rs[PS_COUNT] & 0xFF) as usize).min(8);
        k.rgb_in[..n].copy_from_slice(&rs[PS_RGB_IN..PS_RGB_IN + n]);
        k.rgb_out[..n].copy_from_slice(&rs[PS_RGB_OUT..PS_RGB_OUT + n]);
        k.alpha_in[..n].copy_from_slice(&rs[PS_ALPHA_IN..PS_ALPHA_IN + n]);
        k.alpha_out[..n].copy_from_slice(&rs[PS_ALPHA_OUT..PS_ALPHA_OUT + n]);
        k.final_abcd = rs[PS_FINAL_ABCD];
        k.final_efg = rs[PS_FINAL_EFG];
        k.count = rs[PS_COUNT] & 0x1_11FF;
        k.tex_modes = rs[PS_TEXMODES] & 0xF_FFFF;
        k.dot_map = rs[PS_DOTMAP] & 0xFFF;
        k.input_tex = rs[PS_INPUTTEX] & 0x31_0000;
        k.compare = rs[PS_COMPARE] & 0xFFFF;
        k
    }

    /// Returns the 16-bit per-stage signed-channel mask (`dot_map >> 16`).
    #[inline]
    #[must_use]
    pub const fn tsign(&self) -> u32 {
        self.dot_map >> 16
    }

    /// Returns the 4-bit point-sampled signed-stage mask (`(dot_map >> 12) & 15`).
    #[inline]
    #[must_use]
    pub const fn tpoint(&self) -> u32 {
        (self.dot_map >> 12) & 15
    }

    /// Returns the 4-bit pre-flipped signed-stage mask (`input_tex & 15`).
    #[inline]
    #[must_use]
    pub const fn tflip(&self) -> u32 {
        self.input_tex & 15
    }

    /// Returns the 2-bit color-key operation for `stage`.
    #[inline]
    #[must_use]
    pub const fn ckey_op(&self, stage: u32) -> u32 {
        (self.tex_modes >> (20 + 2 * stage)) & 3
    }

    /// Returns `true` if `stage`'s texture format has no alpha channel for
    /// color-key comparison.
    #[inline]
    #[must_use]
    pub const fn ckey_noalpha(&self, stage: u32) -> bool {
        ((self.tex_modes >> (28 + stage)) & 1) != 0
    }

    /// Returns `true` if `stage` binds a texture of a different kind than its
    /// texture mode expects (e.g. 2D under `CUBEMAP` or cube under `PROJECT2D`).
    #[inline]
    #[must_use]
    pub const fn tkind(&self, stage: u32) -> bool {
        ((self.compare >> (16 + stage)) & 1) != 0
    }
}

/// Output of [`psh_gen_fs`]: generated GLSL source and bitmask of any
/// unsupported `PST_*` texture modes encountered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PshGenOutput {
    /// Generated GLSL 4.50 fragment shader source.
    pub glsl: String,
    /// Bitmask (`1 << mode`) of texture modes that fell back to `PROJECT2D` or
    /// partial emulation.
    pub unsupported_modes: u32,
}

fn reg_name(r: u32, is_final: bool) -> &'static str {
    const REGS: [&str; 16] = [
        "vec4(0.0)",
        "C0",
        "C1",
        "fogr",
        "v0",
        "v1",
        "vec4(0.0)",
        "vec4(0.0)",
        "t0",
        "t1",
        "t2",
        "t3",
        "r0",
        "r1",
        "v1r0",
        "efp",
    ];
    if !is_final && r >= 14 {
        return "vec4(0.0)";
    }
    REGS[(r & 15) as usize]
}

fn write_in_expr(out: &mut String, input: u32, alpha: bool, is_final: bool, half: &str) {
    let r = reg_name(input & 0xF, is_final);
    let a = (input & 0x10) != 0;
    let x = if alpha {
        format!("{r}.{}", if a { 'a' } else { 'b' })
    } else {
        format!("{r}.{}", if a { "aaa" } else { "rgb" })
    };
    match (input >> 5) & 7 {
        0 => {
            let _ = write!(out, "max({x}, 0.0)");
        }
        1 => {
            let _ = write!(out, "(1.0 - clamp({x}, 0.0, 1.0))");
        }
        2 => {
            let _ = write!(out, "(2.0 * max({x}, 0.0) - 1.0)");
        }
        3 => {
            let _ = write!(out, "(-2.0 * max({x}, 0.0) + 1.0)");
        }
        4 => {
            let _ = write!(out, "(max({x}, 0.0) - {half})");
        }
        5 => {
            let _ = write!(out, "(-max({x}, 0.0) + {half})");
        }
        6 => {
            let _ = write!(out, "({x})");
        }
        _ => {
            let _ = write!(out, "(-({x}))");
        }
    }
}

fn format_out_expr(out_word: u32, v: &str, half: &str) -> String {
    match (out_word >> 15) & 7 {
        1 => format!("({v} - {half})"),
        2 => format!("({v} * 2.0)"),
        3 => format!("(({v} - {half}) * 2.0)"),
        4 => format!("({v} * 4.0)"),
        6 => format!("({v} * 0.5)"),
        _ => format!("({v})"),
    }
}

fn dst_name(r: u32) -> Option<&'static str> {
    match r & 15 {
        4 => Some("v0"),
        5 => Some("v1"),
        8 => Some("t0"),
        9 => Some("t1"),
        10 => Some("t2"),
        11 => Some("t3"),
        12 => Some("r0"),
        13 => Some("r1"),
        _ => None,
    }
}

fn write_combiner_stage(out: &mut String, k: &PshKey, s: usize, half: &str) {
    let ri = k.rgb_in[s];
    let ro = k.rgb_out[s];
    let ai = k.alpha_in[s];
    let ao = k.alpha_out[s];
    let c0 = if (k.count & 0x1000) != 0 { s } else { 0 };
    let c1 = 8 + if (k.count & 0x1_0000) != 0 { s } else { 0 };

    let _ = writeln!(
        out,
        "  {{ /* combiner stage {s} */\n\
         \x20   vec4 C0 = col(pc.psc[{c0}]), C1 = col(pc.psc[{c1}]);"
    );
    const VARS: [char; 4] = ['A', 'B', 'C', 'D'];
    for (i, &v) in VARS.iter().enumerate() {
        let shift = 24 - 8 * (i as u32);
        let _ = write!(out, "    vec3 {v} = ");
        write_in_expr(out, (ri >> shift) & 0xFF, false, false, half);
        let _ = write!(out, ";\n    float {v}a = ");
        write_in_expr(out, (ai >> shift) & 0xFF, true, false, half);
        out.push_str(";\n");
    }
    let _ = writeln!(
        out,
        "    bool mx = {};",
        if (k.count & 0x100) != 0 { "r0.a > 0.5" } else { "(uint(r0.a * 255.0) & 1u) == 1u" }
    );
    let _ = writeln!(
        out,
        "    vec3 ab = {}, cd = {};",
        if (ro & 0x2000) != 0 { "vec3(dot(A, B))" } else { "A * B" },
        if (ro & 0x1000) != 0 { "vec3(dot(C, D))" } else { "C * D" }
    );
    let _ = writeln!(
        out,
        "    vec3 ms = {};",
        if (ro & 0x4000) != 0 { "mx ? cd : ab" } else { "ab + cd" }
    );
    let _ = writeln!(
        out,
        "    float aab = Aa * Ba, acd = Ca * Da, ams = {};",
        if (ao & 0x4000) != 0 { "mx ? acd : aab" } else { "aab + acd" }
    );

    const RV: [&str; 3] = ["ab", "cd", "ms"];
    const AV: [&str; 3] = ["aab", "acd", "ams"];
    for i in 0..3 {
        let re = format_out_expr(ro, RV[i], half);
        let ae = format_out_expr(ao, AV[i], half);
        let _ = writeln!(out, "    {} = clamp({re}, -1.0, 1.0);", RV[i]);
        let _ = writeln!(out, "    {} = clamp({ae}, -1.0, 1.0);", AV[i]);
    }

    const SHIFTS: [u32; 3] = [4, 0, 8];
    for i in 0..3 {
        if let Some(d) = dst_name(ro >> SHIFTS[i]) {
            let _ = writeln!(out, "    {d}.rgb = {};", RV[i]);
        }
    }
    for i in 0..3 {
        if let Some(d) = dst_name(ao >> SHIFTS[i]) {
            let _ = writeln!(out, "    {d}.a = {};", AV[i]);
        }
    }
    if (ro & 0x8_0000) != 0
        && let Some(d) = dst_name(ro >> 4)
    {
        let _ = writeln!(out, "    {d}.a = ab.b;");
    }
    if (ro & 0x4_0000) != 0
        && let Some(d) = dst_name(ro)
    {
        let _ = writeln!(out, "    {d}.a = cd.b;");
    }
    out.push_str("  }\n");
}

fn write_final_combiner(out: &mut String, k: &PshKey, half: &str) {
    let abcd = k.final_abcd;
    let efg = k.final_efg;
    out.push_str("  vec4 outc;\n");
    if abcd == 0 && efg == 0 {
        let _ = writeln!(
            out,
            "  outc = vec4(mix(fogr.rgb, clamp({}, 0.0, 1.0), fogf), clamp(r0.a, 0.0, 1.0));",
            if k.specular != 0 { "v1.rgb + r0.rgb" } else { "r0.rgb" }
        );
        return;
    }
    out.push_str("  {\n    vec4 C0 = col(pc.psc[16]), C1 = col(pc.psc[17]);\n");
    out.push_str("    vec3 E = clamp(");
    write_in_expr(out, (efg >> 24) & 0xFF, false, false, half);
    out.push_str(", 0.0, 1.0);\n    vec3 F = clamp(");
    write_in_expr(out, (efg >> 16) & 0xFF, false, false, half);
    out.push_str(", 0.0, 1.0);\n    vec4 efp = vec4(E * F, 0.0);\n");
    let _ = writeln!(
        out,
        "    vec4 v1r0 = vec4({} + {}, 0.0);",
        if (efg & 0x40) != 0 { "(1.0 - v1.rgb)" } else { "v1.rgb" },
        if (efg & 0x20) != 0 { "(1.0 - r0.rgb)" } else { "r0.rgb" }
    );
    if (efg & 0x80) != 0 {
        out.push_str("    v1r0 = clamp(v1r0, 0.0, 1.0);\n");
    }
    const VARS: [char; 4] = ['A', 'B', 'C', 'D'];
    for (i, &v) in VARS.iter().enumerate() {
        let shift = 24 - 8 * (i as u32);
        let _ = write!(out, "    vec3 {v} = clamp(");
        write_in_expr(out, (abcd >> shift) & 0xFF, false, true, half);
        out.push_str(", 0.0, 1.0);\n");
    }
    out.push_str("    float G = clamp(");
    write_in_expr(out, (efg >> 8) & 0xFF, true, true, half);
    out.push_str(", 0.0, 1.0);\n    outc = vec4(A * B + (1.0 - A) * C + D, G);\n  }\n");
}

fn write_shadow_sample(out: &mut String, k: &PshKey, s: u32, project3d: bool) {
    const MAX_VALS: [&str; 4] = ["1.0", "16777215.0", "65535.0", "511.9375"];
    const OPS: [&str; 8] = [
        "",
        "lessThan",
        "equal",
        "lessThanEqual",
        "greaterThan",
        "notEqual",
        "greaterThanEqual",
        "",
    ];
    let func = usize::from((k.shadow >> 4) & 7);
    let fmt = usize::from((k.shadow_fmt >> (2 * s)) & 3);
    if func == 0 || func == 7 {
        let _ = writeln!(out, "  vec4 t{s} = vec4({});", if func != 0 { "1.0" } else { "0.0" });
        return;
    }
    let r = if project3d { "clamp(pq.z, 0.0, m)" } else { "0.0" };
    let _ = writeln!(
        out,
        "  vec4 t{s};\n\
         \x20 {{ uint ti = pc.tex[{s}] & 0xFFFFu, si = pc.tex[{s}] >> 16;\n\
         \x20   vec3 pq = nvproj(vTex{s});\n\
         \x20   vec2 uv = pq.xy;\n\
         \x20   vec2 sz = vec2(textureSize(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[0]), 0));\n\
         \x20   if ((pc.flags & (1u << {s}u)) != 0u)\n\
         \x20     uv /= sz / ((pc.flags & (256u << {s}u)) != 0u ? float(pc.flags >> 24) : 1.0);\n\
         \x20   float m = {max_v}, r = {r};\n\
         \x20   vec4 d = textureGather(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv) * m;\n\
         \x20   vec4 p = vec4({op}(d, vec4(r)));\n\
         \x20   vec2 f = fract(uv * sz - 0.5);\n\
         \x20   t{s} = vec4(mix(mix(p.w, p.z, f.x), mix(p.x, p.y, f.x), f.y));",
        max_v = MAX_VALS[fmt],
        op = OPS[func]
    );
    if k.debug == 17 {
        let _ = writeln!(out, "    shdbg = vec4(d.x / m, r / m, t{s}.x, 1.0);");
    }
    out.push_str("  }\n");
}

fn write_alpha_kill(out: &mut String, k: &PshKey, s: u32, m: u32) {
    if ((k.alpha_kill >> s) & 1) != 0
        && !matches!(m, PST_NONE | PST_PASSTHRU | PST_CLIPPLANE | PST_DOTPRODUCT)
    {
        let _ = writeln!(out, "  if (t{s}.a == 0.0) discard;");
    }
}

fn write_color_key(out: &mut String, k: &PshKey, s: u32, m: u32) {
    let op = k.ckey_op(s);
    if op == 0 || matches!(m, PST_NONE | PST_PASSTHRU | PST_CLIPPLANE | PST_DOTPRODUCT) {
        return;
    }
    let mask = if k.ckey_noalpha(s) { 0x00FF_FFFFu32 } else { 0xFFFF_FFFFu32 };
    let action = match op {
        1 => format!("t{s}.a = 0.0;"),
        2 => format!("t{s} = vec4(0.0);"),
        _ => "discard;".to_owned(),
    };
    let _ = writeln!(
        out,
        "  if (ckey(t{s}, 0x{:08x}u, 0x{mask:08x}u)) {{ {action} }}",
        k.ckey[s as usize]
    );
}

fn signed_stage(k: &PshKey, s: u32) -> bool {
    let m = (k.tex_modes >> (5 * s)) & 0x1F;
    if ((k.tsign() >> (4 * s)) & 15) == 0
        || ((k.fbfetch >> s) & 1) != 0
        || (((k.shadow >> s) & 1) != 0 && (m == PST_PROJECT2D || m == PST_PROJECT3D))
    {
        return false;
    }
    !matches!(m, PST_NONE | PST_PASSTHRU | PST_CLIPPLANE | PST_DOTPRODUCT)
}

fn tex_in_name(k: &PshKey, input_stage: u32) -> String {
    format!("{}{input_stage}", if signed_stage(k, input_stage) { "tr" } else { "t" })
}

fn bump_in_expr(k: &PshKey, input_stage: u32) -> String {
    if signed_stage(k, input_stage) && ((k.tsign() >> (4 * input_stage)) & 12) == 12 {
        format!("t{input_stage}.bg")
    } else {
        format!("sgn8({}{input_stage}.bg)", if signed_stage(k, input_stage) { "tr" } else { "t" })
    }
}

fn signed_helpers_glsl(rect_code: &str) -> String {
    format!(
        "vec4 sgn4(vec4 c) {{\n\
  vec4 v = floor(c * 255.0 + 0.5);\n\
  return max(mix(v, v - 256.0, greaterThanEqual(v, vec4(128.0))) / 127.0, -1.0);\n\
}}\n\
float bil(vec4 c, vec2 w) {{ return mix(mix(c.w, c.z, w.x), mix(c.x, c.y, w.x), w.y); }}\n\
vec4 sbilod(uint ti, uint si, vec2 uv, int l) {{\n\
  vec2 sz = vec2(textureSize(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[0]), l));\n\
  vec2 p = uv * sz - 0.5, i = floor(p), w = p - i;\n\
  float lv = float(l);\n\
  vec4 t00 = sgn4(textureLod(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), (i + vec2(0.5, 0.5)) / sz, lv));\n\
  vec4 t10 = sgn4(textureLod(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), (i + vec2(1.5, 0.5)) / sz, lv));\n\
  vec4 t01 = sgn4(textureLod(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), (i + vec2(0.5, 1.5)) / sz, lv));\n\
  vec4 t11 = sgn4(textureLod(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), (i + vec2(1.5, 1.5)) / sz, lv));\n\
  mat4 c = transpose(mat4(t01, t11, t10, t00));\n\
  return vec4(bil(c[0], w), bil(c[1], w), bil(c[2], w), bil(c[3], w));\n\
}}\n\
vec4 samps(uint s, vec2 uv, vec4 f, bvec4 m, bool pt) {{\n\
  uint ti = pc.tex[s] & 0xFFFFu, si = pc.tex[s] >> 16;\n\
{rect_code}\
  if ((pc.flags & (1u << s)) != 0u)\n\
    uv /= vec2(textureSize(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[0]), 0)) /\n\
          ((pc.flags & (256u << s)) != 0u ? float(pc.flags >> 24) : 1.0);\n\
  int nl = textureQueryLevels(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]));\n\
  if (pt)\n\
    return mix(f, sgn4(f), m);\n\
  if (nl > 1) {{\n\
    float lx = textureQueryLod(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv).x;\n\
    int l0 = clamp(int(floor(lx)), 0, nl - 1);\n\
    float lf = clamp(lx - float(l0), 0.0, 1.0);\n\
    vec4 v = sbilod(ti, si, uv, l0);\n\
    if (lf > 0.0 && l0 + 1 < nl) v = mix(v, sbilod(ti, si, uv, l0 + 1), lf);\n\
    return mix(f, v, m);\n\
  }}\n\
  vec2 w = fract(uv * vec2(textureSize(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[0]), 0)) - 0.5);\n\
  vec4 r = sgn4(textureGather(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv, 0));\n\
  vec4 g = sgn4(textureGather(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv, 1));\n\
  vec4 b = sgn4(textureGather(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv, 2));\n\
  vec4 a = sgn4(textureGather(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv, 3));\n\
  return mix(f, vec4(bil(r, w), bil(g, w), bil(b, w), bil(a, w)), m);\n\
}}\n"
    )
}

/// Generates GLSL 4.50 fragment shader source for an NV2A pixel-shader key.
#[must_use]
pub fn psh_gen_fs(k: &PshKey, opts: ShaderGenOpts) -> PshGenOutput {
    let mut out = String::with_capacity(8192);
    let interp = if k.flat != 0 { "flat " } else { "" };

    let mut half = "0.5";
    let nstages = ((k.count & 0xFF) as usize).min(8);
    if (k.count & 0x100) != 0 {
        for s in 0..nstages {
            if ((k.rgb_out[s] | k.alpha_out[s]) & 0x4000) != 0 {
                half = "(128.0 / 255.0)";
                break;
            }
        }
    }

    let mut unsup = 0u32;
    let hilo1 = (0..3).any(|s| ((k.dot_map >> (4 * s)) & 7) == 4);

    let rect_code = if (k.vol & PSH_RECT4) != 0 {
        "  { uint r = floatBitsToUint(pc.scr[s]);\n\
         \x20   if (r != 0u)\n\
         \x20     uv = nvrectr(uv, r, (pc.flags & (256u << s)) != 0u ? 0.5 / float(pc.flags >> 24) : 0.5); }\n"
    } else if (k.vol & PSH_RECT) != 0 {
        "  { uint r = floatBitsToUint(pc.fog.w);\n\
         \x20   if (r != 0u && s == ((r >> 28 & 1u) | (r >> 30 & 2u)))\n\
         \x20     uv = nvrect(uv, (pc.flags & (256u << s)) != 0u ? 0.5 / float(pc.flags >> 24) : 0.5); }\n"
    } else {
        ""
    };

    let any_signed = (0..4u32).any(|s| signed_stage(k, s));
    let sfun = if any_signed { signed_helpers_glsl(rect_code) } else { String::new() };

    let _ = write!(
        out,
        "#version 450\n#extension GL_EXT_nonuniform_qualifier : require\n{}",
        push_glsl(opts.push_ssbo)
    );
    let _ = write!(
        out,
        "layout(set = 0, binding = 0) uniform texture2D uTex2D[];\n\
         layout(set = 0, binding = 1) uniform sampler uSmp[];\n\
         layout(set = 0, binding = 2) uniform textureCube uTexCube[];\n\
         layout(set = 0, binding = 3) uniform texture3D uTex3D[];\n\
         layout(location = 0) {interp}in vec4 vDiffuse;\n\
         layout(location = 1) {interp}in vec4 vSpecular;\n\
         layout(location = 2) in vec4 vTex0i;\n\
         layout(location = 3) in vec4 vTex1i;\n\
         layout(location = 4) in vec4 vTex2i;\n\
         layout(location = 5) in vec4 vTex3i;\n\
         layout(location = 6) in float vFog;\n"
    );
    if k.wbuf != 0 {
        out.push_str(WBUF_IN_GLSL);
    }
    if (k.fbfetch & !FB_ZEQ) != 0 || k.sblend != 0 {
        out.push_str(
            "layout(input_attachment_index = 0, set = 2, binding = 0) uniform subpassInput uFb;\n",
        );
    }
    if (k.fbfetch & FB_ZEQ) != 0 {
        out.push_str(ZEQ_DECL_GLSL);
    }
    out.push_str("layout(location = 0) out vec4 oColor;\n");
    out.push_str("vec4 col(uint c) { return unpackUnorm4x8(c).zyxw; }\n");
    out.push_str(NVPROJ_GLSL);
    if k.two_d != 0 {
        out.push_str(UNSNAP_GLSL);
    }
    if (k.vol & (PSH_RECT | PSH_RECT4)) != 0 {
        out.push_str(NVRECT_GLSL);
    }
    let _ = write!(
        out,
        "vec4 samp(uint s, vec2 uv) {{\n\
         \x20 uint ti = pc.tex[s] & 0xFFFFu, si = pc.tex[s] >> 16;\n\
         {rect_code}\
         \x20 if ((pc.flags & (1u << s)) != 0u)\n\
         \x20   uv /= vec2(textureSize(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[0]), 0)) /\n\
         \x20         ((pc.flags & (256u << s)) != 0u ? float(pc.flags >> 24) : 1.0);\n\
         \x20 return texture(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv);\n\
         }}\n\
         vec4 samp3(uint s, vec3 uvw) {{\n\
         \x20 uint ti = pc.tex[s] & 0xFFFFu, si = pc.tex[s] >> 16;\n\
         \x20 return texture(sampler3D(uTex3D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uvw);\n\
         }}\n\
         vec4 sampc(uint s, vec3 dir) {{\n\
         \x20 if (dir == vec3(0.0)) return vec4(0.0, 0.0, 0.0, 1.0);\n\
         \x20 uint ti = pc.tex[s] & 0xFFFFu, si = pc.tex[s] >> 16;\n\
         \x20 return texture(samplerCube(uTexCube[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), dir);\n\
         }}\n\
         vec3 dmap(uint m, vec4 c) {{\n\
         \x20 if (m == 0u) return c.rgb;\n\
         {hilo_glsl}\
         \x20 if (m == 3u) {{ vec3 v = floor(c.rgb * 255.0 + 0.5);\n\
         \x20   return mix(v, v - 256.0, greaterThanEqual(v, vec3(128.0))) / 127.0; }}\n\
         \x20 if (m >= 4u) {{ vec2 h = c.rg * 2.0 - 1.0;\n\
         \x20   return vec3(h, m == 4u ? 1.0 : sqrt(max(1.0 - dot(h, h), 0.0))); }}\n\
         \x20 return c.rgb * 2.0 - 1.0;\n\
         }}\n\
         vec2 sgn8(vec2 c) {{\n\
         \x20 vec2 v = floor(c * 255.0 + 0.5);\n\
         \x20 return mix(v, v - 256.0, greaterThanEqual(v, vec2(128.0))) / 127.0;\n\
         }}\n",
        hilo_glsl = if hilo1 {
            "  if (m == 4u) { uvec4 i = uvec4(c * 255.0 + 0.5);\n\
             \x20   return vec3(float(i.a << 8 | i.r), float(i.g << 8 | i.b), 65535.0) / 65535.0; }\n"
        } else {
            ""
        }
    );
    out.push_str(&sfun);
    if ((k.compare >> 16) & 0xF) != 0 {
        out.push_str(
            "vec2 cube2d(vec3 d) {\n\
             \x20 vec3 a = abs(d);\n\
             \x20 if (a.x > a.y && a.x > a.z) return vec2(d.x > 0.0 ? -d.z : d.z, d.y) / a.x;\n\
             \x20 if (a.y > a.x && a.y > a.z) return vec2(d.x, d.y > 0.0 ? -d.z : d.z) / a.y;\n\
             \x20 return vec2(d.z > 0.0 ? d.x : -d.x, d.y) / a.z;\n\
             }\n\
             vec4 samp2(uint s, vec2 uv) {\n\
             \x20 uint ti = pc.tex[s] & 0xFFFFu, si = pc.tex[s] >> 16;\n\
             \x20 return texture(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv);\n\
             }\n",
        );
    }
    if ((k.tex_modes >> 20) & 0xFF) != 0 {
        out.push_str(
            "bool ckey(vec4 t, uint key, uint mask) {\n\
             \x20 uvec4 c = uvec4(clamp(t, 0.0, 1.0) * 255.0 + 0.5);\n\
             \x20 return (((c.a << 24) | (c.r << 16) | (c.g << 8) | c.b) & mask) == (key & mask);\n\
             }\n",
        );
    }

    out.push_str("void main() {\n  vec4 v0 = vDiffuse, v1 = vSpecular;\n");
    if k.two_d != 0 {
        out.push_str(
            "  vec4 vTex0 = unsnap(vTex0i), vTex1 = unsnap(vTex1i), vTex2 = unsnap(vTex2i);\n",
        );
    } else {
        out.push_str("  vec4 vTex0 = vTex0i, vTex1 = vTex1i, vTex2 = vTex2i;\n");
    }
    let vtex3_init = if k.point_sprite != 0 {
        "vec4(gl_PointCoord, 1.0, 1.0)"
    } else if k.two_d != 0 {
        "unsnap(vTex3i)"
    } else {
        "vTex3i"
    };
    let _ = writeln!(out, "  vec4 vTex3 = {vtex3_init};");

    for s in 0..4u32 {
        if ((k.tex_modes >> (5 * s)) & 0x1F) == PST_PROJECT2D
            && !k.tkind(s)
            && ((k.vol >> s) & 1) == 0
            && ((k.shadow >> s) & 1) == 0
            && ((k.fbfetch >> s) & 1) == 0
            && !(s == 3 && k.point_sprite != 0)
        {
            if k.two_d != 0 {
                let _ = writeln!(out, "  vec4 vTex{s}S = snap2d({s}u, vTex{s});");
            } else {
                let _ = writeln!(out, "  vec4 vTex{s}S = vTex{s};");
            }
        }
    }

    if k.wbuf != 0 {
        out.push_str(WBUF_CALC_GLSL);
    }

    let fd = if k.fog_abs != 0 { "abs(vFog)" } else { "vFog" };
    match k.fog {
        0 => out.push_str("  float fogf = 1.0;\n"),
        1 => out.push_str("  float fogf = isnan(vFog) ? 1.0 : clamp(vFog, 0.0, 1.0);\n"),
        2 => {
            let _ = writeln!(out, "  float fogf = exp(-{fd} * pc.fog.z);");
        }
        3 => {
            let _ = writeln!(out, "  float fd = {fd} * pc.fog.z;\n  float fogf = exp(-fd * fd);");
        }
        _ => {
            let _ = writeln!(out, "  float fogf = (pc.fog.y - {fd}) / (pc.fog.y - pc.fog.x);");
        }
    }
    if k.fog >= 2 {
        out.push_str("  fogf = isnan(fogf) ? 1.0 : clamp(fogf, 0.0, 1.0);\n");
    }
    out.push_str(
        "  vec4 fogr = vec4(col(pc.fog_color).rgb, fogf);\n\
         \x20 float dot1 = 0.0, dot2 = 0.0, dot3 = 0.0;\n",
    );
    if k.debug == 17 {
        out.push_str("  vec4 shdbg = vec4(0.0, 0.0, 0.0, 1.0);\n");
    }

    for s in 0..4u32 {
        let m = (k.tex_modes >> (5 * s)) & 0x1F;
        let input_stage = match s {
            3 => (k.input_tex >> 20) & 3,
            2 => (k.input_tex >> 16) & 1,
            _ => 0,
        };
        let dm = if s != 0 { (k.dot_map >> (4 * (s - 1))) & 7 } else { 0 };
        let dotmode = s != 0
            && (m == PST_DOTPRODUCT
                || (PST_DOT_ST..=PST_DOT_STR_CUBE).contains(&m)
                || m == PST_DOT_RFLCT_SPEC_CONST);
        if dotmode {
            let tn = tex_in_name(k, input_stage);
            let _ = writeln!(out, "  dot{s} = dot(vTex{s}.xyz, dmap({dm}u, {tn}));");
        }
        if s == 2 && m == PST_DOT_RFLCT_DIFF {
            let in3 = (k.input_tex >> 20) & 3;
            let dm3 = (k.dot_map >> 8) & 7;
            let tn3 = tex_in_name(k, in3);
            let _ = writeln!(out, "  dot3 = dot(vTex3.xyz, dmap({dm3}u, {tn3}));");
        }
        if ((k.fbfetch >> s) & 1) != 0 {
            let _ = writeln!(
                out,
                "  vec4 t{s} = subpassLoad(uFb){};",
                if k.out_bgra != 0 { ".bgra" } else { "" }
            );
            write_alpha_kill(&mut out, k, s, m);
            write_color_key(&mut out, k, s, m);
            continue;
        }
        if ((k.shadow >> s) & 1) != 0 && (m == PST_PROJECT2D || m == PST_PROJECT3D) {
            write_shadow_sample(&mut out, k, s, m == PST_PROJECT3D);
            write_alpha_kill(&mut out, k, s, m);
            write_color_key(&mut out, k, s, m);
            continue;
        }

        match m {
            PST_NONE => {
                let _ = writeln!(out, "  vec4 t{s} = vec4(0.0, 0.0, 0.0, 1.0);");
            }
            PST_PASSTHRU => {
                let _ = writeln!(out, "  vec4 t{s} = clamp(vTex{s}, 0.0, 1.0);");
            }
            PST_CLIPPLANE => {
                let _ = writeln!(out, "  vec4 t{s} = vec4(0.0);");
                const COMPS: [char; 4] = ['x', 'y', 'z', 'w'];
                for (c, &ch) in COMPS.iter().enumerate() {
                    let op =
                        if ((k.compare >> (4 * s + (c as u32))) & 1) != 0 { ">=" } else { "<" };
                    let _ = writeln!(out, "  if (vTex{s}.{ch} {op} 0.0) discard;");
                }
            }
            PST_PROJECT2D => {
                if k.tkind(s) {
                    let _ = writeln!(
                        out,
                        "  vec4 t{s};\n\
                         \x20 {{ vec2 p = nvproj(vTex{s}).xy;\n\
                         \x20   t{s} = sampc({s}u, normalize(vec3(1.0, p.y, -p.x))); }}"
                    );
                } else if ((k.vol >> s) & 1) != 0 {
                    let _ =
                        writeln!(out, "  vec4 t{s} = samp3({s}u, vec3(nvproj(vTex{s}).xy, 0.0));");
                } else {
                    let suffix = if s == 3 && k.point_sprite != 0 { "" } else { "S" };
                    let _ = writeln!(out, "  vec4 t{s} = samp({s}u, nvproj(vTex{s}{suffix}).xy);");
                }
            }
            PST_PROJECT3D => {
                let _ = writeln!(out, "  vec4 t{s} = samp3({s}u, nvproj(vTex{s}));");
            }
            PST_CUBEMAP => {
                if k.tkind(s) {
                    let _ = writeln!(out, "  vec4 t{s} = samp2({s}u, cube2d(vTex{s}.xyz));");
                } else {
                    let _ = writeln!(out, "  vec4 t{s} = sampc({s}u, vTex{s}.xyz);");
                }
            }
            PST_BUMPENVMAP | PST_BUMPENVMAP_LUM => {
                if s == 0 {
                    unsup |= 1u32 << m;
                    out.push_str("  vec4 t0 = samp(0u, nvproj(vTex0).xy);\n");
                } else {
                    const MAT: [[&str; 2]; 4] = [
                        ["", ""],
                        ["pc.bump.x", "pc.bump.y"],
                        ["pc.bump.z", "pc.bump.w"],
                        ["pc.bump3.x", "pc.bump3.y"],
                    ];
                    let bi = bump_in_expr(k, input_stage);
                    let _ = writeln!(
                        out,
                        "  vec4 t{s};\n\
                         \x20 {{ vec2 d = mat2(unpackHalf2x16({m0}), unpackHalf2x16({m1})) * {bi};",
                        m0 = MAT[s as usize][0],
                        m1 = MAT[s as usize][1]
                    );
                    if ((k.vol >> s) & 1) != 0 {
                        let _ = writeln!(
                            out,
                            "    t{s} = samp3({s}u, vec3(vTex{s}.xy + d, vTex{s}.z));"
                        );
                    } else {
                        let _ = writeln!(out, "    t{s} = samp({s}u, vTex{s}.xy + d);");
                    }
                    if m == PST_BUMPENVMAP_LUM {
                        let tn = tex_in_name(k, input_stage);
                        let _ = writeln!(
                            out,
                            "    vec2 l = unpackHalf2x16(pc.bumpl[{}]);\n\
                             \x20   t{s}.rgb *= clamp(l.x * {tn}.r + l.y, 0.0, 1.0);",
                            s - 1
                        );
                    }
                    out.push_str("  }\n");
                }
            }
            PST_DPNDNT_AR | PST_DPNDNT_GB => {
                if s == 0 {
                    unsup |= 1u32 << m;
                    out.push_str("  vec4 t0 = samp(0u, nvproj(vTex0).xy);\n");
                } else {
                    let tn = tex_in_name(k, input_stage);
                    let swz = if m == PST_DPNDNT_AR { "ar" } else { "gb" };
                    let _ = writeln!(
                        out,
                        "  vec4 t{s};\n\
                         \x20 {{ uint ti = pc.tex[{s}] & 0xFFFFu, si = pc.tex[{s}] >> 16;\n\
                         \x20   t{s} = texture(sampler2D(uTex2D[nonuniformEXT(ti)], \
                         uSmp[nonuniformEXT(si)]), {tn}.{swz}); }}"
                    );
                }
            }
            PST_DOT_STR_3D => {
                if k.tkind(s) {
                    let _ = writeln!(out, "  vec4 t{s} = samp2({s}u, vec2(dot1, dot2));");
                } else {
                    let _ = writeln!(out, "  vec4 t{s} = samp3({s}u, vec3(dot1, dot2, dot3));");
                }
            }
            PST_DOTPRODUCT => {
                let _ = writeln!(out, "  vec4 t{s} = vec4(0.0);");
            }
            PST_DOT_ST => {
                let _ = writeln!(out, "  vec4 t{s} = samp({s}u, vec2(dot{}, dot{s}));", s - 1);
            }
            PST_DOT_STR_CUBE | PST_DOT_RFLCT_DIFF => {
                if k.tkind(s) {
                    let _ =
                        writeln!(out, "  vec4 t{s} = samp2({s}u, cube2d(vec3(dot1, dot2, dot3)));");
                } else {
                    let _ = writeln!(out, "  vec4 t{s} = sampc({s}u, vec3(dot1, dot2, dot3));");
                }
            }
            PST_DOT_RFLCT_SPEC | PST_DOT_RFLCT_SPEC_CONST => {
                let fetch = match (k.tkind(s), s == 3) {
                    (true, true) => "samp2(3u, cube2d(rv))",
                    (true, false) => "samp2(2u, cube2d(rv))",
                    (false, true) => "sampc(3u, rv)",
                    (false, false) => "sampc(2u, rv)",
                };
                let _ = writeln!(
                    out,
                    "  vec4 t{s};\n\
                     \x20 {{ vec3 n = vec3(dot1, dot2, dot3), e = vec3(vTex1.w, vTex2.w, vTex3.w);\n\
                     \x20   vec3 rv = 2.0 * n * dot(n, e) / max(dot(n, n), 1e-8) - e;\n\
                     \x20   t{s} = {fetch}; }}"
                );
                if m == PST_DOT_RFLCT_SPEC_CONST {
                    unsup |= 1u32 << m;
                }
            }
            _ => {
                unsup |= 1u32 << m;
                let _ =
                    writeln!(out, "  vec4 t{s} = samp({s}u, nvproj(vTex{s}).xy); /* mode {m} */");
            }
        }

        if signed_stage(k, s) {
            let g = (k.tsign() >> (4 * s)) & 15;
            let mask = format!(
                "bvec4({}, {}, {}, {})",
                (g & 2) != 0,
                (g & 4) != 0,
                (g & 8) != 0,
                (g & 1) != 0
            );
            if ((k.input_tex >> s) & 1) != 0 {
                let _ = writeln!(
                    out,
                    "  vec4 tr{s} = mix(t{s}, mod(floor(t{s} * 255.0 + 0.5) + 128.0, 256.0) / 255.0, {mask});\n\
                     \x20 t{s} = mix(t{s}, clamp((t{s} * 255.0 - 128.0) / 127.0, -1.0, 1.0), {mask});"
                );
            } else {
                let _ = writeln!(out, "  vec4 tr{s} = t{s};");
                if m == PST_PROJECT2D && ((k.vol >> s) & 1) == 0 {
                    let pt = ((k.tpoint() >> s) & 1) != 0;
                    let _ = writeln!(
                        out,
                        "  t{s} = samps({s}u, nvproj(vTex{s}).xy, t{s}, {mask}, {pt});"
                    );
                } else {
                    let _ = writeln!(out, "  t{s} = mix(t{s}, sgn4(t{s}), {mask});");
                }
            }
        }

        write_alpha_kill(&mut out, k, s, m);
        write_color_key(&mut out, k, s, m);
    }

    out.push_str(
        "  vec4 r0 = vec4(0.0, 0.0, 0.0, t0.a), r1 = vec4(0.0);\n\
         \x20 vec4 t0s = t0, t3s = t3;\n",
    );
    for s in 0..nstages {
        write_combiner_stage(&mut out, k, s, half);
    }
    write_final_combiner(&mut out, k, half);
    out.push_str("  outc = clamp(outc, 0.0, 1.0);\n");

    if k.alpha_test != 0 && k.alpha_func < 8 {
        let cmp = ALPHA_CMP_GLSL[usize::from(k.alpha_func)];
        let _ = writeln!(
            out,
            "  {{ float a = floor(outc.a * 255.0 + 0.5), r = floor(pc.alpha_ref * 255.0 + 0.5);\n\
             \x20   if (!({cmp})) discard; }}"
        );
    }
    if (k.fbfetch & FB_ZEQ) != 0 {
        out.push_str(zeq_test_glsl(k.fbfetch));
    }

    const DBG: [&str; 17] = [
        "outc",
        "t0",
        "v0",
        "r0",
        "vec4(vec3(fogf), 1.0)",
        "v1",
        "t3",
        "vec4(vec3(r0.a), 1.0)",
        "t2",
        "((int(gl_FragCoord.y) & 16) == 0 ? t1 : vec4(vec3(clamp(vTex1.z / vTex1.w / 65535.0, 0.0, 1.0)), 1.0))",
        "vec4(vec3(vSpecular.a), 1.0)",
        "vec4(vec3(t0.a), 1.0)",
        "vec4(vec3(t3.a), 1.0)",
        "vec4(fract(vTex3.xy / vTex3.w), 0.0, 1.0)",
        "vec4(clamp(abs(vTex3.xyz) * 0.25, 0.0, 1.0), 1.0)",
        "t3s",
        "t0s",
    ];
    let dbg = match k.debug {
        0..=16 => DBG[usize::from(k.debug)],
        17 if (k.shadow & 15) != 0 => "shdbg",
        18 => "vec4(1.0, 0.0, 1.0, 1.0)",
        19 => "t1",
        20 => "r1",
        21 => "vec4(clamp(abs(vTex2.xyz) * 0.25, 0.0, 1.0), 1.0)",
        22 => "vec4(normalize(vTex2.xyz) * 0.5 + 0.5, 1.0)",
        23 => "vec4(any(isnan(vTex2)) ? 1.0 : 0.0, any(isinf(vTex2)) ? 1.0 : 0.0, 0.0, 1.0)",
        24 => "sampc(2u, vec3(0.3, 0.5, 0.8))",
        _ => "outc",
    };
    let _ = writeln!(out, "  oColor = {dbg};");
    if k.out_bgra != 0 {
        out.push_str("  oColor = oColor.bgra;\n");
    }
    out.push_str(signed_blend_glsl(k.sblend));
    if k.wbuf != 0 {
        out.push_str(WBUF_STORE_GLSL);
    } else if (k.vol & PSH_ZCUT) != 0 {
        out.push_str(
            "  { float zo = uintBitsToFloat(pc.psc[18]) + uintBitsToFloat(pc.psc[19]) *\n\
             \x20       max(abs(dFdx(gl_FragCoord.z)), abs(dFdy(gl_FragCoord.z))) * 16777215.0;\n\
             \x20   gl_FragDepth = clamp(floor(gl_FragCoord.z * 16777215.0 + zo) / 16777215.0, 0.0, 1.0); }\n",
        );
    }
    out.push_str("}\n");

    let glsl = if opts.fixed_slots { glsl_fixed_slots(&out) } else { out };
    PshGenOutput { glsl, unsupported_modes: unsup }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn psh_key_from_regs_masks_fields_and_ignores_inactive_stages() {
        let mut rs = [0xFFFF_FFFFu32; PS_REGS];
        rs[PS_COUNT] = 0x1_1102; // 2 stages, MSB mux, per-stage C0 & C1
        rs[PS_TEXMODES] = 0xFFFF_FFFF;
        rs[PS_DOTMAP] = 0xFFFF_FFFF;
        rs[PS_INPUTTEX] = 0xFFFF_FFFF;
        rs[PS_COMPARE] = 0xFFFF_FFFF;

        let k = PshKey::from_regs(&rs);
        assert_eq!(k.count, 0x1_1102);
        assert_eq!(k.tex_modes, 0xF_FFFF);
        assert_eq!(k.dot_map, 0xFFF);
        assert_eq!(k.input_tex, 0x31_0000);
        assert_eq!(k.compare, 0xFFFF);
        assert_eq!(k.rgb_in[0], 0xFFFF_FFFF);
        assert_eq!(k.rgb_in[1], 0xFFFF_FFFF);
        assert_eq!(k.rgb_in[2], 0);
        assert_eq!(k.alpha_out[7], 0);
    }

    #[test]
    fn psh_gen_fs_emits_combiner_stage_shadow_fog_and_alpha_test() {
        let mut k = PshKey {
            count: 0x101, // 1 stage + MSB mux
            tex_modes: PST_PROJECT2D | (PST_PROJECT3D << 5),
            fog: 4,
            alpha_test: 1,
            alpha_func: 6, // >=
            shadow: (1 << 1) | (1 << 4),
            shadow_fmt: 1 << 2,
            wbuf: 1,
            ..PshKey::default()
        };
        // Stage 0 RGB: A=t0, B=v0, output AB -> r0, MUX bit set (triggers 128/255 half bias).
        k.rgb_in[0] = (0x08 << 24) | (0x04 << 16);
        k.rgb_out[0] = (0x0C << 4) | 0x4000;
        k.alpha_in[0] = (0x18 << 24) | (0x14 << 16);
        k.alpha_out[0] = 0x0C << 4;

        let res = psh_gen_fs(&k, ShaderGenOpts::default());
        assert_eq!(res.unsupported_modes, 0);
        assert!(res.glsl.starts_with("#version 450\n"));
        assert!(res.glsl.contains("/* combiner stage 0 */"));
        assert!(res.glsl.contains("textureGather"));
        assert!(res.glsl.contains("if (!(a >= r)) discard;"));
        assert!(res.glsl.contains("gl_FragDepth = wDepth;"));
    }
}

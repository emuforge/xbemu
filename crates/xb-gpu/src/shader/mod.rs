//! NV2A shader code generators (GLSL 4.50).
//!
//! Pure, safe Rust generators for all four NV2A shader paths:
//! - [`ff`]: D3D8 fixed-function vertex/pixel shaders and NV2A Kelvin hardware
//!   fixed-function vertex shaders.
//! - [`vsh`]: NV2A programmable vertex shader microcode (`xvs`) to GLSL 4.50,
//!   plus constant/input usage analysis and fog-table classification.
//! - [`psh`]: NV2A texture shader stages and 8-stage + final register combiners
//!   to GLSL 4.50.
//! - [`uber`]: Uniform-buffer-driven vertex/fixed-function/pixel interpreter
//!   shaders used as stand-ins while specialized pipelines compile.

pub mod ff;
pub mod psh;
pub mod spv;
pub mod uber;
pub mod vsh;

/// Target Vulkan shader stage for generated GLSL source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum HleShaderStage {
    /// Vertex shader stage.
    Vertex = 0,
    /// Fragment (pixel) shader stage.
    Fragment = 1,
    /// Compute shader stage.
    Compute = 2,
}

/// Device-quirk and descriptor-layout options controlling generated GLSL.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ShaderGenOpts {
    /// Place the shared push block in a read-only storage buffer (`set = 3,
    /// binding = 0`) instead of `layout(push_constant)` for devices with
    /// `< 256`-byte push-constant limits.
    pub push_ssbo: bool,
    /// Nudge clip-space `z == w` slightly inside to work around drivers whose
    /// depth buffer corrupts at `z == w`.
    pub zw_nudge: bool,
    /// Emulate `depthClamp` in the vertex shader when the device lacks
    /// hardware depth clamping.
    pub zclamp: bool,
    /// Rewrite bindless unsized descriptor arrays and `nonuniformEXT` into
    /// fixed-size per-draw descriptor arrays for devices without descriptor
    /// indexing.
    pub fixed_slots: bool,
    /// Use smaller-factor threshold `mulz`/`madz` helpers to avoid compiler
    /// crashes on drivers that cannot lower the equality-based `mulz` pattern.
    pub mulz_min: bool,
    /// Invert clip-space depth (`1 - z`) and flip the host viewport depth range
    /// to `[1, 0]` for improved far-plane depth precision (`Sonic Heroes`).
    pub zinv: bool,
    /// Replace `NaN` / infinite vertex fog outputs with finite sentinel values
    /// on drivers that do not preserve `NaN` across shader stages (MoltenVK).
    pub fognan: bool,
    /// Emulate sampler LOD bias in fragment shaders on devices without
    /// `samplerMipLodBias` support (MoltenVK, requires `fixed_slots`).
    pub lod_bias: bool,
    /// Emulate custom sampler border colours via a second white-border sampler
    /// set on devices without custom border colours (Qualcomm).
    pub border_two: bool,
}

// ---- NV2A vertex attribute formats ----

/// Vertex attribute type: 4 unsigned bytes in `B G R A` order (`D3DCOLOR`).
pub const VAT_UB_D3D: u8 = 0;
/// Vertex attribute type: signed 16-bit normalized integers.
pub const VAT_S1: u8 = 1;
/// Vertex attribute type: 32-bit IEEE floats.
pub const VAT_F: u8 = 2;
/// Vertex attribute type: unsigned normalized bytes in memory order.
pub const VAT_UB_OGL: u8 = 4;
/// Vertex attribute type: signed 16-bit unnormalized integers.
pub const VAT_S32K: u8 = 5;
/// Vertex attribute type: packed signed normalized `11:11:10` in one 32-bit word.
pub const VAT_CMP: u8 = 6;

/// Extracts the 4-bit NV2A attribute type (`VAT_*`) from a format byte.
#[inline]
#[must_use]
pub const fn vat_type(fmt: u8) -> u8 {
    fmt & 0xF
}

/// Extracts the component count (`0..=4`) fetched for an NV2A attribute format
/// byte (`0` = disabled; raw count `7` is `FLOAT2H` / 3W, fetching 3
/// components placed into `x`, `y`, `w`).
#[inline]
#[must_use]
pub const fn vat_count(fmt: u8) -> u8 {
    let n = fmt >> 4;
    if n == 7 { 3 } else { n }
}

// ---- Shared push-constant block (std430, 256 bytes) ----

/// Byte size of the shared `Push` uniform / storage block (`std430`).
pub const PUSH_CONSTANTS_SIZE: usize = 256;

/// Host representation of the 256-byte `Push` block shared by every generated
/// vertex and fragment shader (`std430` layout).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct PushConstants {
    /// `world * view * projection` column-major matrix (or carried fog values
    /// for programmable vertex shaders that do not write `oFog`).
    pub mvp: [f32; 16],
    /// D3D screen pixels to NDC scale `(2 * aa / target_w, -2 * aa / target_h)`.
    pub vp: [f32; 2],
    /// Stage 3 bump-environment matrix packed as two half-float pairs.
    pub bump3: [u32; 2],
    /// Per-stage bindless `(image_index | (sampler_index << 16))` descriptors.
    pub tex: [u32; 4],
    /// `D3DRS_TEXTUREFACTOR` packed as `D3DCOLOR`.
    pub tfactor: u32,
    /// Stages 1..3 bump-environment `(LSCALE, LOFFSET)` half-float pairs.
    pub bumpl: [u32; 3],
    /// Normalized alpha-test reference (`ALPHAREF / 255.0`).
    pub alpha_ref: f32,
    /// Per-draw flags: bits `0..4` linear texel-coord stages, bits `4..8`
    /// scaled-target stages (for `snap2d`), bits `8..12` scaled-surface linear
    /// stages, bit 12 AA edge suppression (`TEXEL_EDGE_FLAG`), bit 13 2D draw
    /// (`FLAT2D_FLAG`), bits `16..24` target scale, bits `24..32` resolution
    /// scale.
    pub flags: u32,
    /// Depth normalization scale `1 / depth_max` (`2^-n` for integer depth).
    pub zscale: f32,
    /// `D3DRS_FOGCOLOR` packed as `D3DCOLOR`.
    pub fog_color: u32,
    /// `(FOGSTART, FOGEND, FOGDENSITY, linear_rect_bits)`.
    pub fog: [f32; 4],
    /// Pixel combiner constants (`C0[0..8]`, `C1[0..8]`, final `C0`/`C1`),
    /// followed by W-buffer / Z-cut offset and slope bits in slots `18` and `19`.
    pub psc: [u32; 20],
    /// Fixed-function screen transform `(scale_x, scale_y, off_x, off_y)` or
    /// per-stage linear clip-rect words for programmable shaders.
    pub scr: [f32; 4],
    /// Stages 1 (`[0..2]`) and 2 (`[2..4]`) bump-environment matrices packed as
    /// half-float pairs.
    pub bump: [u32; 4],
}

impl Default for PushConstants {
    fn default() -> Self {
        Self {
            mvp: [0.0; 16],
            vp: [0.0; 2],
            bump3: [0; 2],
            tex: [0; 4],
            tfactor: 0,
            bumpl: [0; 3],
            alpha_ref: 0.0,
            flags: 0,
            zscale: 0.0,
            fog_color: 0,
            fog: [0.0; 4],
            psc: [0; 20],
            scr: [0.0; 4],
            bump: [0; 4],
        }
    }
}

/// GLSL member list of the shared `Push` block (`std430`, 256 bytes).
pub const PUSH_MEMBERS_GLSL: &str = "\
  mat4 mvp;\n\
  vec2 vp;\n\
  uvec2 bump3;\n\
  uvec4 tex;\n\
  uint tfactor;\n\
  uint bumpl[3];\n\
  float alpha_ref;\n\
  uint flags;\n\
  float zscale;\n\
  uint fog_color;\n\
  vec4 fog;\n\
  uint psc[20];\n\
  vec4 scr;\n\
  uvec4 bump;\n";

/// GLSL declaration of `pc` as a `push_constant` uniform block.
pub const PUSH_GLSL: &str = "\
layout(push_constant, std430) uniform Push {\n\
  mat4 mvp;\n\
  vec2 vp;\n\
  uvec2 bump3;\n\
  uvec4 tex;\n\
  uint tfactor;\n\
  uint bumpl[3];\n\
  float alpha_ref;\n\
  uint flags;\n\
  float zscale;\n\
  uint fog_color;\n\
  vec4 fog;\n\
  uint psc[20];\n\
  vec4 scr;\n\
  uvec4 bump;\n\
} pc;\n";

/// GLSL declaration of `pc` as a `set = 3, binding = 0` readonly SSBO.
pub const PUSH_SSBO_GLSL: &str = "\
layout(set = 3, binding = 0, std430) readonly buffer Push {\n\
  mat4 mvp;\n\
  vec2 vp;\n\
  uvec2 bump3;\n\
  uvec4 tex;\n\
  uint tfactor;\n\
  uint bumpl[3];\n\
  float alpha_ref;\n\
  uint flags;\n\
  float zscale;\n\
  uint fog_color;\n\
  vec4 fog;\n\
  uint psc[20];\n\
  vec4 scr;\n\
  uvec4 bump;\n\
} pc;\n";

/// Returns the GLSL declaration for the shared `pc` block as either a push
/// constant block (`use_ssbo == false`) or a `set = 3` storage buffer
/// (`use_ssbo == true`).
#[inline]
#[must_use]
pub const fn push_glsl(use_ssbo: bool) -> &'static str {
    if use_ssbo { PUSH_SSBO_GLSL } else { PUSH_GLSL }
}

/// Rewrites bindless descriptor arrays and `nonuniformEXT(...)` qualifiers in
/// generated GLSL into fixed-size descriptor arrays (`[4]` textures, `[5]`
/// samplers) for devices without descriptor indexing.
#[must_use]
pub fn glsl_fixed_slots(src: &str) -> String {
    const REWRITES: [(&str, &str); 6] = [
        ("#extension GL_EXT_nonuniform_qualifier : require\n", ""),
        ("nonuniformEXT(", "("),
        ("uTex2D[];", "uTex2D[4];"),
        ("uTexCube[];", "uTexCube[4];"),
        ("uTex3D[];", "uTex3D[4];"),
        ("uSmp[];", "uSmp[5];"),
    ];

    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while !rest.is_empty() {
        let mut matched = false;
        for &(from, to) in &REWRITES {
            if let Some(after) = rest.strip_prefix(from) {
                out.push_str(to);
                rest = after;
                matched = true;
                break;
            }
        }
        if !matched {
            let mut chars = rest.chars();
            if let Some(ch) = chars.next() {
                out.push(ch);
                rest = chars.as_str();
            }
        }
    }
    out
}

/// Bit shift of the signed 9-bit `1/16`-level LOD bias encoded inside fixed
/// sampler indices when [`ShaderGenOpts::lod_bias`] is enabled.
pub const LODB_SHIFT: u32 = 3;

/// Maximum magnitude of the encoded `1/16`-level LOD bias.
pub const LODB_MAX: i32 = 255;

fn closing_delim(s: &str) -> Option<usize> {
    let mut depth = 0i32;
    for (idx, b) in s.bytes().enumerate() {
        match b {
            b'(' | b'[' => depth += 1,
            b')' | b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(idx);
                }
            }
            _ => {}
        }
    }
    None
}

fn lodb_rewrite(out: &mut String, mut s: &str) -> bool {
    const SMP: &str = "uSmp[";
    const TEX: &str = "texture(sampler";
    const LOD: &str = "textureQueryLod(";

    while !s.is_empty() {
        let is_smp = s.starts_with(SMP) && !s.starts_with("uSmp[0]");
        let is_tex = s.starts_with(TEX);
        let is_lod = s.starts_with(LOD);
        if !is_smp && !is_tex && !is_lod {
            let next = s[1..].find(['u', 't']).map_or(s.len(), |i| i + 1);
            out.push_str(&s[..next]);
            s = &s[next..];
            continue;
        }
        let Some(open) = s.find(['[', '(']) else {
            return false;
        };
        let Some(rel_close) = closing_delim(&s[open..]) else {
            return false;
        };
        let close = open + rel_close;
        if is_smp {
            let inner = &s[open + 1..close];
            if inner.is_empty() || inner.as_bytes()[0].is_ascii_digit() {
                out.push_str(&s[..=close]);
            } else {
                out.push_str("uSmp[(");
                out.push_str(inner);
                out.push_str(") & 7u]");
            }
            s = &s[close + 1..];
            continue;
        }
        let call_body = &s[open + 1..close];
        let Some(smp_rel) = call_body.find(SMP) else {
            return false;
        };
        let smp_pos = open + 1 + smp_rel;
        let Some(ie_rel) = closing_delim(&s[smp_pos + 4..]) else {
            return false;
        };
        let ie = smp_pos + 4 + ie_rel;
        if is_lod && !s[close + 1..].starts_with(".x") {
            return false;
        }
        if is_lod {
            out.push_str("max(");
        }
        out.push_str(&s[..=open]);
        if !lodb_rewrite(out, &s[open + 1..close]) {
            return false;
        }
        let idx_expr = &s[smp_pos + 5..ie];
        if is_lod {
            out.push_str(").y + lodb(");
            out.push_str(idx_expr);
            out.push_str("), 0.0)");
            s = &s[close + 3..];
        } else {
            out.push_str(", lodb(");
            out.push_str(idx_expr);
            out.push_str("))");
            s = &s[close + 1..];
        }
    }
    true
}

/// Rewrites fixed-slot fragment GLSL (already passed through
/// [`glsl_fixed_slots`]) so sampler LOD bias is added inside the shader via
/// `lodb(si)` on devices without `samplerMipLodBias` (MoltenVK).
#[must_use]
pub fn glsl_lod_bias(src: &str) -> Option<String> {
    const DECL: &str = "uniform sampler uSmp[5];\n";
    let Some(pos) = src.find(DECL) else {
        return Some(src.to_owned());
    };
    let split = pos + DECL.len();
    let mut out = String::with_capacity(src.len() + 256);
    out.push_str(&src[..split]);
    let shift = 20 + LODB_SHIFT;
    out.push_str(&format!(
        "float lodb(uint si) {{ return float(int(si << 20) >> {shift}u) / 16.0; }}\n"
    ));
    if !lodb_rewrite(&mut out, &src[split..]) {
        return None;
    }
    Some(out)
}

/// Returns the GLSL `mulz` (and `madz` when `mulz_min` is `true`) arithmetic
/// helpers matching NV2A's zero-times-anything-is-zero rule.
#[inline]
#[must_use]
pub const fn mulz_glsl(mulz_min: bool) -> &'static str {
    if mulz_min {
        "vec4 mulz(vec4 a, vec4 b) { return mix(a * b, vec4(0.0), lessThan(min(abs(a), abs(b)), vec4(uintBitsToFloat(0x00800000u)))); }\n\
         vec4 madz(vec4 a, vec4 b, vec4 c) { return mix(a * b + c, c, lessThan(min(abs(a), abs(b)), vec4(uintBitsToFloat(0x00800000u)))); }\n"
    } else {
        "vec4 mulz(vec4 a, vec4 b) {\n\
         \x20 vec4 r = a * b;\n\
         \x20 vec4 z = vec4(equal(a, vec4(0.0))) + vec4(equal(b, vec4(0.0)));\n\
         \x20 return mix(r, vec4(0.0), greaterThan(z, vec4(0.0)));\n\
         }\n"
    }
}

/// GLSL compensated 4-component dot product matching NV2A single-rounded DP4,
/// falling back to zero-safe `mulz` summation when a product overflows or is
/// `NaN` (must follow [`mulz_glsl`]).
pub const NVDOT_GLSL: &str = "\
float nvdot(vec4 a, vec4 b) {\n\
  precise vec4 p = a * b;\n\
  precise vec4 e = fma(a, b, -p);\n\
  precise float s = p.x + p.y, t = s - p.x;\n\
  precise float r = (p.x - (s - t)) + (p.y - t);\n\
  precise float s2 = s + p.z;\n\
  t = s2 - s;\n\
  r += (s - (s2 - t)) + (p.z - t);\n\
  precise float s3 = s2 + p.w;\n\
  t = s3 - s2;\n\
  r += (s2 - (s3 - t)) + (p.w - t);\n\
  precise float o = s3 + (r + ((e.x + e.y) + (e.z + e.w)));\n\
  return isnan(o) ? dot(mulz(a, b), vec4(1.0)) : o;\n\
}\n";

/// Number of 32-bit words inserted into a SPIR-V module by [`spv_mark`].
pub const SPV_MARK_WORDS: usize = 4;

/// Inserts an unused 32-bit `OpConstant` carrying `mark` into a valid SPIR-V
/// binary so drivers with unkeyed external shader caches distinguish modules
/// compiled under different device feature/extension sets.
///
/// Returns `None` if `spv` is not valid SPIR-V or declares no 32-bit integer
/// or float type.
#[must_use]
pub fn spv_mark(spv: &[u32], mark: u32) -> Option<Vec<u32>> {
    const HEAD: usize = 5;
    const BOUND: usize = 3;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_FLOAT: u32 = 22;
    const OP_CONSTANT: u32 = 43;

    let nw = spv.len();
    if nw < HEAD || spv[0] != 0x0723_0203 {
        return None;
    }
    let mut i = HEAD;
    while i < nw {
        let word0 = spv[i];
        let op = word0 & 0xFFFF;
        let wc = (word0 >> 16) as usize;
        if wc == 0 || wc > nw - i {
            return None;
        }
        let next = i + wc;
        if (op == OP_TYPE_INT || op == OP_TYPE_FLOAT) && wc >= 3 && spv[i + 2] == 32 {
            let mut out = Vec::with_capacity(nw + SPV_MARK_WORDS);
            out.extend_from_slice(&spv[..next]);
            let new_id = out[BOUND];
            out[BOUND] = new_id.checked_add(1)?;
            out.push(((SPV_MARK_WORDS as u32) << 16) | OP_CONSTANT);
            out.push(spv[i + 1]);
            out.push(new_id);
            out.push(mark);
            out.extend_from_slice(&spv[next..]);
            return Some(out);
        }
        i = next;
    }
    None
}

// ---- Shared GLSL helpers & flags ----

/// GLSL helper clamping or wrapping linear texture coordinates inside a
/// sub-rectangle of a larger surface (`nvaxis`, `nvrectr`, `nvrect`).
pub const NVRECT_GLSL: &str = "\
float nvaxis(float u, float n, uint m, float e) {\n\
  if (m == 1u && (u < 0.0 || u > n)) return -65536.0;\n\
  if (m == 2u) u -= n * floor(u / n);\n\
  else if (m == 3u) { u -= 2.0 * n * floor(u / (2.0 * n)); u = u < n ? u : 2.0 * n - u; }\n\
  return clamp(u, e, n - e);\n\
}\n\
vec2 nvrectr(vec2 uv, uint r, float e) {\n\
  return vec2(nvaxis(uv.x, float((r & 0xFFFu) + 1u), (r >> 24) & 3u, e),\n\
              nvaxis(uv.y, float(((r >> 12) & 0xFFFu) + 1u), (r >> 26) & 3u, e));\n\
}\n\
vec2 nvrect(vec2 uv, float e) { return nvrectr(uv, floatBitsToUint(pc.fog.w), e); }\n";

/// Vertex shader epilogue nudging `gl_Position.z == gl_Position.w` slightly
/// inside to avoid depth-buffer corruption on affected GPUs.
pub const ZW_NUDGE_GLSL: &str =
    "  if (gl_Position.z == gl_Position.w) gl_Position.z *= 0.999999;\n";

/// Vertex shader epilogue clamping `gl_Position.z` to `[0, gl_Position.w]` on
/// devices without hardware `depthClamp`.
pub const ZCLAMP_GLSL: &str =
    "  if (gl_Position.w > 0.0) gl_Position.z = clamp(gl_Position.z, 0.0, gl_Position.w);\n";

/// Fragment shader input declaration for W-buffering (`location = 9`).
pub const WBUF_IN_GLSL: &str = "layout(location = 9) in float vW;\n";

/// Emits GLSL converting screen-space depth `z` (in `0..2^n - 1`) to `[0, 1]`
/// stored in `out` using two-term exact scaling for 16-bit and 24-bit integer
/// depth formats.
#[must_use]
pub fn znorm_glsl(z: &str, out: &str) -> String {
    format!(
        "  precise float {out} = {z} * pc.zscale + {z} * (pc.zscale == uintBitsToFloat(0x33800000u) ||\n\
      pc.zscale == uintBitsToFloat(0x37800000u) ? pc.zscale * pc.zscale : 0.0);\n"
    )
}

/// NV2A `ARL` floor bias (`1 / 16384`): large enough to absorb fp32 rounding
/// error on integer bone indices without perturbing small negative table
/// fractions (Ed, Edd n Eddy).
pub const ARL_OVER_GLSL: &str = "1.0 / 16384.0";

/// `PushConstants::flags` bit indicating 2x horizontal NV2A antialiasing.
pub const AA_X2_FLAG: u32 = 16384;

/// `PushConstants::flags` bit indicating 2x vertical NV2A antialiasing.
pub const AA_Y2_FLAG: u32 = 32768;

/// GLSL point-size multiplier for 2x2 antialiased targets (Juiced sun glare).
pub const POINT_AA_GLSL: &str = "((pc.flags & 49152u) == 49152u ? 2.0 : 1.0)";

/// Vertex shader epilogue replacing `NaN`/infinite fog coordinates with a
/// finite sentinel on drivers that drop `NaN` across stages (MoltenVK).
pub const FOGNAN_VS_GLSL: &str = "  vFog = isnan(vFog) ? 1e30 : clamp(vFog, -1e18, 1e18);\n";

/// Fragment shader predicate treating both `NaN` and the `FOGNAN_VS_GLSL`
/// sentinel as unfogged (MoltenVK).
pub const FOGNAN_PS_GLSL: &str = "(isnan(fogf) || vFog > 1e20)";

/// Emits GLSL mapping normalized depth `zn` through the draw's per-draw
/// `SET_CLIP_MIN`/`SET_CLIP_MAX` range (`pc.mvp[2].xy`, IndyCar Series).
#[must_use]
pub fn zrange_glsl(zn: &str) -> String {
    format!("  if (pc.mvp[2].y != 0.0) {zn} = ({zn} - pc.mvp[2].x) * pc.mvp[2].y;\n")
}

/// Emits GLSL converting an integer 24-bit depth step `d` (`0..=2^24 - 1`) to
/// the single-rounded float `d / (2^24 - 1)` stored in `out` (Super Monkey
/// Ball Deluxe on AMD).
#[must_use]
pub fn d24_step_glsl(d: &str, out: &str) -> String {
    format!(
        "    {{ precise float zq = {d} * uintBitsToFloat(0x33800000u);\n\
           \x20     precise float zr = zq + uintBitsToFloat(max(floatBitsToUint(zq), 0x0C000000u) - 0x0C000000u);\n\
           \x20     {out} = bitCount(uint({d})) == 1u ? uintBitsToFloat(floatBitsToUint(zr) + 1u) : zr; }}\n"
    )
}

/// Emits GLSL quantizing `gl_FragCoord.z` plus offset `zo` to 24-bit integer
/// depth steps using `roundEven` and [`d24_step_glsl`] (NFL 2K3 on AMD).
#[must_use]
pub fn d24_cut_glsl(zo: &str) -> String {
    let mut s = format!(
        "    float zd = clamp(roundEven(gl_FragCoord.z * 16777215.0 + {zo}), 0.0, 16777215.0);\n"
    );
    s.push_str(&d24_step_glsl("zd", "gl_FragDepth"));
    s
}

/// CPU equivalent of [`d24_cut_glsl`]: rounds `z * 16777215 + zo` to nearest
/// even integer in `[0, 16777215]` and divides by `16777215.0`.
#[inline]
#[must_use]
pub fn hle_d24_cut(z: f32, zo: f64) -> f32 {
    ((f64::from(z) * 16_777_215.0 + zo).round_ties_even().clamp(0.0, 16_777_215.0) / 16_777_215.0)
        as f32
}

/// Emits iterative clip-z refinement so `out / w` recovers `zn` accurately,
/// clamping in-range vertices to `w` and pushing `w > 1e9` far corners past
/// the far plane (JSRF Graffiti icons, TMNT, RalliSport Challenge 2).
#[must_use]
pub fn zclip_fit_glsl(zn: &str, w: &str, out: &str) -> String {
    format!(
        "  for (int zi = 0; zi < 2; zi++) {{\n\
           \x20   precise float zq = {out} / {w};\n\
           \x20   if (zq != {zn} && {out} != 0.0) {out} = uintBitsToFloat(floatBitsToUint({out}) +\n\
           \x20       ((zq < {zn}) == (((floatBitsToUint({out}) ^ floatBitsToUint({w})) >> 31) == 0u) ?\n\
           \x20        1u : 0xFFFFFFFFu));\n\
           \x20 }}\n\
           \x20 if ({zn} >= 0.0 && {zn} <= 1.0 && abs({out}) > abs({w})) {out} = {w};\n\
           \x20 if ({zn} > 1.0 && abs({w}) > 1e9) {out} += abs({w}) * 1e-6;\n"
    )
}

/// Emits clip-space depth computation `out` from normalized depth `zn` and `w`.
#[must_use]
pub fn zclip_glsl(zn: &str, w: &str, out: &str) -> String {
    let mut s = format!("  precise float {out} = {zn} * {w};\n");
    s.push_str(&zclip_fit_glsl(zn, w, out));
    s
}

/// Emits reversed-depth-aware clip-space depth computation (`pc.mvp[1].w != 0`
/// flips clip depth to `(1 - zn) * w` paired with host viewport depth `[1, 0]`,
/// Sonic Heroes).
#[must_use]
pub fn zclip_inv_glsl(zn: &str, w: &str, out: &str) -> String {
    let fit = zclip_fit_glsl(zn, w, out);
    format!(
        "  precise float {out};\n\
           \x20 if (pc.mvp[1].w != 0.0) {{\n\
           \x20   {out} = (1.0 - {zn}) * {w};\n\
           \x20   if ({zn} > 1.0 && abs({w}) > 1e9) {out} -= abs({w}) * 1e-6;\n\
           \x20 }} else {{\n\
           \x20   {out} = {zn} * {w};\n\
           {fit}\
           \x20 }}\n"
    )
}

/// W-buffer quantization mode: no extra truncation.
pub const WCUT_NONE: f32 = 0.0;
/// W-buffer quantization mode: integer depth step floor (24-bit on float host).
pub const WCUT_INT: f32 = 1.0;
/// W-buffer quantization mode: 16-bit float depth (12-bit mantissa truncation).
pub const WCUT_F16: f32 = 2.0;
/// W-buffer quantization mode: 24-bit float depth (16-bit mantissa truncation).
pub const WCUT_F24: f32 = 3.0;

/// Fragment shader prologue computing W-buffer depth with polygon offset
/// derivatives and format step quantization before any `discard`.
pub const WBUF_CALC_GLSL: &str = "\
  float wRaw = vW + uintBitsToFloat(pc.psc[18]) + uintBitsToFloat(pc.psc[19]) *\n\
      max(abs(dFdx(vW)), abs(dFdy(vW)));\n\
  if (pc.mvp[2].y == 1.0) wRaw = floor(wRaw);\n\
  else if (pc.mvp[2].y != 0.0) wRaw = uintBitsToFloat(floatBitsToUint(wRaw) &\n\
      (pc.mvp[2].y == 2.0 ? 0xFFFFF800u : 0xFFFFFF80u));\n\
  precise float wN = wRaw * pc.zscale + wRaw * (pc.zscale == uintBitsToFloat(0x33800000u) ||\n\
      pc.zscale == uintBitsToFloat(0x37800000u) ? pc.zscale * pc.zscale : 0.0);\n\
  float wDepth = clamp(wN, 0.0, 1.0);\n";

/// Fragment shader epilogue discarding out-of-range W-buffer samples
/// (`SET_CLIP_MIN`/`SET_CLIP_MAX` in `pc.mvp[2].x` and `pc.mvp[1].w`) and
/// writing the W-buffer depth to `gl_FragDepth` (Matrix: Path of Neo, Halo 2).
pub const WBUF_STORE_GLSL: &str = "\
  if (vW < pc.mvp[2].x || vW > pc.mvp[1].w) discard;\n\
  gl_FragDepth = wDepth;\n";

/// `fbfetch` bit requesting an EQUAL-pass depth-tolerance discard for 24-bit
/// depth buffers.
pub const FB_ZEQ24: u8 = 0x20;
/// `fbfetch` bit requesting an EQUAL-pass depth-tolerance discard for 16-bit
/// depth buffers.
pub const FB_ZEQ16: u8 = 0x40;
/// Mask of all EQUAL-pass depth-tolerance bits in `fbfetch`.
pub const FB_ZEQ: u8 = FB_ZEQ24 | FB_ZEQ16;
/// Placeholder input attachment index for the depth attachment `uZ` (stripped
/// during SPIR-V post-processing for dynamic rendering local read).
pub const IA_DEPTH: u32 = 7;

/// Fragment shader declaration for the depth input attachment `uZ`.
pub const ZEQ_DECL_GLSL: &str =
    "layout(input_attachment_index = 7, set = 2, binding = 1) uniform subpassInput uZ;\n";

/// Returns the GLSL depth-tolerance discard statement for EQUAL passes using
/// `fbfetch` (`FB_ZEQ16` vs `FB_ZEQ24`).
#[inline]
#[must_use]
pub const fn zeq_test_glsl(fbfetch: u8) -> &'static str {
    if (fbfetch & FB_ZEQ16) != 0 {
        "  if (gl_FragCoord.z < subpassLoad(uZ).r - 2.0 / 65535.0) discard;\n"
    } else {
        "  if (gl_FragCoord.z < subpassLoad(uZ).r - 4.0 / 16777215.0) discard;\n"
    }
}

/// Returns the GLSL W-buffer EQUAL-pass depth-tolerance discard statement
/// (`HLE_ZEQ_WTEST_GLSL`).
#[must_use]
pub fn zeq_wtest_glsl(fbfetch: u8) -> String {
    let step = if (fbfetch & FB_ZEQ16) != 0 { "1.0 / 65535.0" } else { "1.0 / 16777215.0" };
    let mut s = znorm_glsl("((2.0 * vW - wRaw) * (1.0 + 1.0 / 524288.0))", "wBack");
    s.push_str(&format!("  if (wBack < subpassLoad(uZ).r - {step}) discard;\n"));
    s
}

/// GLSL projective texture coordinate divider matching NV2A `q = 0` behavior
/// without generating `NaN`.
pub const NVPROJ_GLSL: &str = "\
vec3 nvproj(vec4 t) {\n\
  float iq = abs(t.w) > 1.0e-30 ? 1.0 / t.w : 3.0e38;\n\
  vec3 p = t.xyz * iq;\n\
  return vec3(clamp(p.xy, -1.0e7, 1.0e7), clamp(p.z, -1.0e30, 1.0e30));\n\
}\n";

/// Emits the `-1/32` subpixel screen-position shift for `v`, skipping the shift
/// on exact whole-pixel vertices with `w == 1.0` (Urban Chaos: Riot Response).
#[must_use]
pub fn subpixel_glsl(v: &str, w: &str) -> String {
    format!(
        "  {v} -= ({w} == 1.0 ? vec2(notEqual(fract({v}), vec2(0.0))) : vec2(1.0)) * 0.03125;\n"
    )
}

/// CPU equivalent of [`subpixel_glsl`].
#[inline]
#[must_use]
pub fn scr_place(v: f32, w: f32) -> f32 {
    if w == 1.0 && v == v.floor() { v } else { v - 0.03125 }
}

/// Emits sample-corner alignment for antialiased draws sharing a non-AA depth
/// buffer or depth-only pass (`aa_corner`, Deus Ex: Invisible War).
#[must_use]
pub fn aa_corner_glsl(v: &str) -> String {
    format!(
        "  if ((pc.flags & 20480u) == 16384u)\n\
         \x20   {v} = {v} * vec2(2.0, (pc.flags & 32768u) != 0u ? 2.0 : 1.0) + 0.5;\n"
    )
}

/// `PushConstants::flags` bit disabling texel-edge snapping (when NV2A
/// hardware antialiasing is active or for points/lines).
pub const TEXEL_EDGE_FLAG: u32 = 4096;

/// `PushConstants::flags` bit marking a flat 2D draw at resolution scale `> 1`.
pub const FLAT2D_FLAG: u32 = 8192;

/// Emits the vertex-shader texel-edge snapping block for screen-space variable
/// `v` and records `vSnap`/`vKey` for 2D draws.
#[must_use]
pub fn texel_edge_glsl(v: &str) -> String {
    format!(
        "  {{ uint rsc = (pc.flags >> 16) & 255u;\n\
           \x20 if (rsc > 1u && (pc.flags & 4096u) == 0u) {{\n\
           \x20   if ((pc.flags & 8192u) != 0u) {{\n\
           \x20     vSnap = floor({v} * 16.0 + 0.5) * 0.0625;\n\
           \x20     {v} = ceil(vSnap - 0.5);\n\
           \x20   }} else {{\n\
           \x20     {v} -= vec2(equal(fract({v}), vec2(0.5))) * (0.5 - 0.5 / float(rsc)); }} }}\n\
           \x20 if (rsc > 1u && (pc.flags & 8192u) != 0u)\n\
           \x20   vKey = vec3(ivec3(gl_VertexIndex, gl_VertexIndex >> 1, gl_VertexIndex ^ gl_VertexIndex >> 1) & 1) * 2.0 - 1.0; }}\n"
    )
}

/// Vertex shader `noperspective` output declarations for 2D snapping (`vSnap`
/// and `vKey`).
pub const SNAP_OUT_GLSL: &str = "\
layout(location = 22) noperspective out vec2 vSnap;\n\
layout(location = 23) noperspective out vec3 vKey;\n";

/// `PushConstants::tex[s]` bit indicating point-sampled nearest directional
/// coordinate nudging (`HLE_TEX_NEAREST`).
pub const TEX_NEAREST: u32 = 0x8000_0000;

/// Bit shift of the 2-bit NV2A convolution filter code in `PushConstants::tex[s]`
/// (`0` = off, `1` = quincunx, `2` = Gaussian cubic).
pub const TEX_CONV_SHIFT: u32 = 29;

/// Mask of the 2-bit NV2A convolution filter code in `PushConstants::tex[s]`.
pub const TEX_CONV_MASK: u32 = 0x6000_0000;

/// `PushConstants::tex[s]` bit enabling 4-sample 2D console-pixel smoothing.
pub const TEX_SMOOTH2D: u32 = 0x1000_0000;

/// GLSL helper implementing NV2A `QUINCUNX` (`k == 1`) and `GAUSSIANCUBIC`
/// (`k >= 2`) convolution texture filters (Xbox dashboard, Pandora Tomorrow).
pub const CONV_GLSL: &str = "\
vec4 sconv(uint ti, uint si, vec2 uv, uint k) {\n\
  vec2 e = 1.0 / vec2(textureSize(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[0]), 0));\n\
  if (k == 1u)\n\
    return 0.5 * texture(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv) +\n\
           0.25 * texture(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv + vec2(-1.0, 0.5) * e) +\n\
           0.25 * texture(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv + vec2(1.0, 0.5) * e);\n\
  return 0.25 * (texture(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv - 0.5 * e) +\n\
                 texture(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv + 0.5 * e) +\n\
                 texture(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv + vec2(-0.5, 0.5) * e) +\n\
                 texture(sampler2D(uTex2D[nonuniformEXT(ti)], uSmp[nonuniformEXT(si)]), uv + vec2(0.5, -0.5) * e));\n\
}\n";

/// Emits the convolution filter dispatch guard inside a 2D texture sampler
/// helper.
#[must_use]
pub fn conv_call_glsl(ti: &str, si: &str, s: &str, uv: &str) -> String {
    format!(
        "  if ((pc.tex[{s}] & 0x60000000u) != 0u) return sconv({ti}, {si}, {uv}, pc.tex[{s}] >> 29 & 3u);\n"
    )
}

/// Shared body computing the directional sign for `HLE_TEX_NEAREST` nudging.
pub const NEAREST_WAY_GLSL: &str = "\
  vec2 q = nvproj(t).xy, g = dFdx(q) + dFdy(q);\n\
  return mix(vec2(1.0), vec2(-1.0), lessThan(g, abs(q) * (-1.0 / 131072.0)));\n";

/// Fragment shader globals (`gNd[4]`) and `ndir` helper for directional
/// point-sampled coordinate nudging.
pub const NEAREST_DIR_GLSL: &str = "\
vec2 gNd[4] = vec2[4](vec2(1.0), vec2(1.0), vec2(1.0), vec2(1.0));\n\
vec2 ndir(uint s, vec4 t) {\n\
  if ((pc.tex[s] & 0x80000000u) == 0u) return vec2(1.0);\n\
  vec2 q = nvproj(t).xy, g = dFdx(q) + dFdy(q);\n\
  return mix(vec2(1.0), vec2(-1.0), lessThan(g, abs(q) * (-1.0 / 131072.0)));\n\
}\n";

/// Emits the `1/256`-texel directional coordinate nudge for point-sampled
/// stages (`HLE_TEX_NEAREST`).
#[must_use]
pub fn nearest_glsl(ti: &str) -> String {
    format!(
        "  if ((pc.tex[s] & 0x80000000u) != 0u)\n\
         \x20   uv += gNd[s] * (1.0 / 256.0) / vec2(textureSize(sampler2D(uTex2D[nonuniformEXT({ti})], uSmp[0]), 0));\n"
    )
}

fn two_d_glsl_inner(vars: &str, ix: &str, big: &str) -> String {
    format!(
        "layout(location = 22) noperspective in vec2 vSnap;\n\
         layout(location = 23) noperspective in vec3 vKey;\n\
         {vars}\
         vec2 gA = vec2(0.0), gB = vec2(0.0), gC = vec2(0.0), gD = vec2(0.0), gV = vec2(0.0), gK = vec2(0.0), gM = vec2(1.0), gW = vec2(0.0);\n\
         bvec2 gOn = bvec2(false), gO = bvec2(false);\n\
         bool gDead = false, gF = true;\n\
         void quad2d() {{\n\
           float r = float((pc.flags >> 16) & 255u), q = 1.0 / r;\n\
           vec2 f = gl_FragCoord.xy, p = f * q;\n\
           vec3 k = vKey, kx = dFdx(k), ky = dFdy(k);\n\
           bvec3 x0 = lessThan(abs(kx), vec3(1.0e-5)), y0 = lessThan(abs(ky), vec3(1.0e-5));\n\
           vec2 x = y0.x && !x0.x ? vec2(kx.x, k.x) : y0.y && !x0.y ? vec2(kx.y, k.y) : y0.z && !x0.z ? vec2(kx.z, k.z) : vec2(1.0e-9, 0.0);\n\
           vec2 y = x0.x && !y0.x ? vec2(ky.x, k.x) : x0.y && !y0.y ? vec2(ky.y, k.y) : x0.z && !y0.z ? vec2(ky.z, k.z) : vec2(1.0e-9, 0.0);\n\
           vec2 w = 1.0 / vec2(x.x, y.x), c = f - w * vec2(x.y, y.y);\n\
           w = abs(w);\n\
           vec2 lo = ceil((c - w) * q - 0.52734375), hi = max(ceil((c + w) * q - 0.52734375), lo + 1.0);\n\
           vec2 i = floor(p - 0.5), l = vec2(lessThan(i, lo));\n\
           gO = greaterThan(l + vec2(greaterThan(i, hi - 1.5)), vec2(0.5));\n\
           gV = abs(p - 0.5 - i - l);\n\
           gA = (min(i + l, hi - 1.0) + 0.5) * r - f; gB = gA + r - 2.0 * r * l;\n\
           gC = lo * r - f; gD = hi * r - f;\n\
           if ((pc.flags & 4096u) != 0u) return;\n\
           vec2 ox = dFdx(vSnap), oy = dFdy(vSnap), d = p - vSnap;\n\
           float det = ox.x * oy.y - oy.x * ox.y;\n\
           if (abs(det) > 1.0e-12) {{\n\
             gK = vec2(d.x * oy.y - oy.x * d.y, ox.x * d.y - d.x * ox.y) / det;\n\
             gM = q / vec2(ox.x, oy.y);\n\
           }}\n\
         }}\n\
         vec4 unsnap(vec4 t) {{ return t + dFdx(t) * gK.x + dFdy(t) * gK.y; }}\n\
         void flat2d(uint s, vec4 t) {{\n\
           vec2 q = nvproj(t).xy, gx = dFdx(q), gy = dFdy(q);\n\
           gU{ix} = q + gx * gK.x + gy * gK.y;\n\
           gx *= gM.x; gy *= gM.y;\n\
           gX{ix} = gx; gY{ix} = gy; gP{ix} = vec4(0.0);\n\
           gL{ix} = 0.0; gG{ix} = false;\n\
           uint fl = pc.flags;\n\
           bool near = (pc.tex[s] & 0x80000000u) != 0u, own = (fl & (16u << s)) != 0u;\n\
           float r = float((fl >> 16) & 255u);\n\
           vec2 z = (fl & (1u << s)) != 0u ? vec2(1.0) :\n\
               vec2(textureSize(sampler2D(uTex2D[nonuniformEXT(pc.tex[s] & 0xFFFFu)], uSmp[0]), 0)) / (own ? r : 1.0);\n\
           vec2 jx = gx * z, jy = gy * z, e = vec2(dot(jx, jx), dot(jy, jy)) * (r * r);\n\
           if (own) {{\n\
             if (!near || min(e.x, e.y) < 0.87890625 || max(e.x, e.y) > 1.12890625) return;\n\
             vec2 f = gl_FragCoord.xy, o = (floor(f / r) + 0.5) * r - f;\n\
             vec2 g = jx + jy, c = gU{ix} * z + jx * o.x + jy * o.y;\n\
             gU{ix} += (floor(c + vec2(g.x < 0.0 ? -1.0 : 1.0, g.y < 0.0 ? -1.0 : 1.0) / 256.0) + 0.5 - c) / z;\n\
             return;\n\
           }}\n\
           float n = min(e.x, e.y);\n\
           bvec2 c = greaterThanEqual(e, vec2(n > 1.5625{big} ? 1.0e30 : near && (pc.tex[s] & 0x10000000u) != 0u ? 1.0e-30 : 0.5625));\n\
           gG{ix} = c.x || c.y; gF = gF && !(near && gG{ix});\n\
           gL{ix} = 0.5 * log2(max(max(e.x, e.y), 1.0e-20) / (r * r));\n\
           vec2 h = 0.5 * r * inversesqrt(max(e, vec2(1.0))), m = clamp(vec2(0.0), gC + h, gD - h);\n\
           if ((pc.tex[s] & 0x10000000u) == 0u) {{\n\
             vec2 f = gl_FragCoord.xy;\n\
             gL{ix} += log2(r);\n\
             gP{ix} = mix(m, (floor(f / r) + 0.5) * r - f, c).xyxy;\n\
             return;\n\
           }}\n\
           gP{ix} = vec4(mix(m, gA, c), mix(m, gB, c));\n\
           gW = mix(gW, gV, c); gOn = bvec2(gOn.x || c.x, gOn.y || c.y);\n\
         }}\n\
         vec2 at2d(uint s, uint i) {{\n\
           return gU{ix} + gX{ix} * ((i & 1u) != 0u ? gP{ix}.z : gP{ix}.x) +\n\
                  gY{ix} * ((i & 2u) != 0u ? gP{ix}.w : gP{ix}.y);\n\
         }}\n\
         float set2d(vec4 c, vec4 e, uint n) {{\n\
           vec4 d = abs(c - e);\n\
           return (n != 1u && n != 4u && max(d.r, max(d.g, d.b)) > 0.002) || (n != 2u && n < 6u && d.a > 0.002) ? 1.0 : 0.0;\n\
         }}\n\
         vec4 mix2d(uint k, vec4 c0, vec4 c1, vec4 c2, vec4 c3, inout bvec4 x) {{\n\
           uint n = (k >> 3) & 7u, m = (k >> 1) & 3u;\n\
           bool f = gF && n != 0u;\n\
           bvec2 o = bvec2(f && gO.x, f && gO.y);\n\
           vec2 v = gW * vec2(equal(gO, o));\n\
           vec4 w = vec4(1.0 - v.x, v.x, 1.0 - v.x, v.x) * vec4(1.0 - v.yy, v.yy);\n\
           if (n != 0u) {{\n\
             vec4 e = vec4(vec3(n == 6u ? 1.0 : n == 7u ? 0.5 : 0.0), n >= 4u ? 1.0 : 0.0);\n\
             if (x.x) c0 = e;\n\
             if (x.y) c1 = e;\n\
             if (x.z) c2 = e;\n\
             if (x.w) c3 = e;\n\
             x.x = x.x && (x.y || gO.x) && (x.z || gO.y) && (x.w || gO.x || gO.y);\n\
             if (o.x || o.y) {{\n\
               vec3 u = vec3(set2d(c1, e, n), set2d(c2, e, n), set2d(c3, e, n));\n\
               if (o.y) {{ vec2 t = w.zw * u.yz; w.xy += t; w.zw -= t; }}\n\
               if (o.x) {{ vec2 t = w.yw * u.xz; w.xz += t; w.yw -= t; }}\n\
             }}\n\
           }} else {{\n\
             w *= vec4(not(x));\n\
             float d = w.x + w.y + w.z + w.w;\n\
             x.x = d < 0.5;\n\
             w /= max(d, 1.0e-6);\n\
           }}\n\
           vec4 a = vec4(c0.a, c1.a, c2.a, c3.a), q = m == 1u ? w * a : m == 2u ? w * (1.0 - a) : w;\n\
           float t = q.x + q.y + q.z + q.w;\n\
           q = t > 1.0e-6 ? q / t : w;\n\
           return vec4(c0.rgb * q.x + c1.rgb * q.y + c2.rgb * q.z + c3.rgb * q.w, dot(w, a));\n\
         }}\n"
    )
}

/// Returns the per-stage 2D sampling helper library (`quad2d`, `unsnap`,
/// `flat2d`, `at2d`, `set2d`, `mix2d`) for specialized pixel shaders.
#[must_use]
pub fn two_d_glsl() -> String {
    two_d_glsl_inner(
        "vec2 gU[4], gX[4], gY[4];\nvec4 gP[4];\nfloat gL[4];\nbool gG[4];\n",
        "[s]",
        "",
    )
}

/// Returns the single-stage 2D sampling helper library for uber fragment
/// shaders.
#[must_use]
pub fn two_d1_glsl() -> String {
    two_d_glsl_inner(
        "vec2 gU, gX, gY;\nvec4 gP;\nfloat gL;\nbool gG, gBig = false;\n",
        "",
        " || gBig",
    )
}

/// Legacy `vSnap` / `unsnap` / `snap2d` helper block for fixed-function pixel
/// shaders.
pub const UNSNAP_GLSL: &str = "\
layout(location = 22) noperspective in vec2 vSnap;\n\
layout(location = 23) noperspective in vec3 vKey;\n\
vec4 unsnap(vec4 t) { return t; }\n\
vec4 snap2d(uint s, vec4 t) { return t; }\n";

/// GLSL 4x4 ordered Bayer dithering helpers (`nvbayer`, `nvdither`) for 16-bit
/// render targets.
pub const DITHER_GLSL: &str = "\
float nvbayer() {\n\
  uvec2 q = uvec2(gl_FragCoord.xy) & 3u;\n\
  const float b[16] = float[16](0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0,\n\
                                3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);\n\
  return (b[q.y * 4u + q.x] + 0.5) / 16.0;\n\
}\n\
vec3 nvdither(vec3 c, vec3 m) { return clamp(c + (nvbayer() - 0.5) * m, 0.0, 1.0); }\n";

/// GLSL comparison expressions for `D3DCMP_* - 0x200` (`0..=7`).
pub const ALPHA_CMP_GLSL: [&str; 8] =
    ["false", "a < r", "a == r", "a <= r", "a > r", "a != r", "a >= r", "true"];

/// Emits GLSL for one pass of a 16-bit render-target fade (`sblend` `5..=8`,
/// Burnout 3 purple boost trails).
#[must_use]
pub fn fade_glsl(sb: &str) -> String {
    format!(
        "  {{ float g = {sb} > 6 ? 32.0 : 64.0;\n\
           \x20 vec3 n = vec3(32.0, g, 32.0);\n\
           \x20 if (({sb} & 1) != 0) oColor = vec4((0.5 - n / 512.0) / (n - 1.0), 0.0);\n\
           \x20 else oColor.rgb = floor(floor(clamp(oColor.rgb, 0.0, 1.0) * 255.0 + 0.5) * n / 256.0) / (n - 1.0); }}\n"
    )
}

/// Returns the GLSL signed-blend / 16-bit fade epilogue for `sblend`:
/// - `0`: none
/// - `1` / `2`: framebuffer-fetch `ADDSIGNED` / `REVSUBTRACTSIGNED` (`uFb`)
/// - `3` / `4`: 2-pass GPU signed blend (positive part / negative magnitude)
/// - `5..=8`: 16-bit target `fade_two_pass` (`5`/`6` R5G6B5, `7`/`8` 555)
#[inline]
#[must_use]
pub const fn signed_blend_glsl(sblend: u8) -> &'static str {
    match sblend {
        0 => "",
        1 => {
            "\
  { ivec4 sv = ivec4(floor(clamp(oColor, 0.0, 1.0) * 255.0 + 0.5));\n\
    ivec4 dv = ivec4(floor(clamp(subpassLoad(uFb), 0.0, 1.0) * 255.0 + 0.5));\n\
    sv -= 256 * (sv >> 7);\n\
    oColor = vec4(clamp(dv + sv, ivec4(0), ivec4(255))) / 255.0; }\n"
        }
        2 => {
            "\
  { ivec4 sv = ivec4(floor(clamp(oColor, 0.0, 1.0) * 255.0 + 0.5));\n\
    ivec4 dv = ivec4(floor(clamp(subpassLoad(uFb), 0.0, 1.0) * 255.0 + 0.5));\n\
    sv -= 256 * (sv >> 7);\n\
    oColor = vec4(clamp(dv - sv, ivec4(0), ivec4(255))) / 255.0; }\n"
        }
        3 => {
            "\
  { ivec4 sv = ivec4(floor(clamp(oColor, 0.0, 1.0) * 255.0 + 0.5));\n\
    sv -= 256 * (sv >> 7);\n\
    oColor = vec4(max(sv, ivec4(0))) / 255.0; }\n"
        }
        4 => {
            "\
  { ivec4 sv = ivec4(floor(clamp(oColor, 0.0, 1.0) * 255.0 + 0.5));\n\
    sv -= 256 * (sv >> 7);\n\
    oColor = vec4(max(-sv, ivec4(0))) / 255.0; }\n"
        }
        5 => {
            "\
  { vec3 n = vec3(32.0, 64.0, 32.0);\n\
    oColor = vec4((0.5 - n / 512.0) / (n - 1.0), 0.0); }\n"
        }
        6 => {
            "\
  { vec3 n = vec3(32.0, 64.0, 32.0);\n\
    oColor.rgb = floor(floor(clamp(oColor.rgb, 0.0, 1.0) * 255.0 + 0.5) * n / 256.0) / (n - 1.0); }\n"
        }
        7 => {
            "\
  { vec3 n = vec3(32.0, 32.0, 32.0);\n\
    oColor = vec4((0.5 - n / 512.0) / (n - 1.0), 0.0); }\n"
        }
        _ => {
            "\
  { vec3 n = vec3(32.0, 32.0, 32.0);\n\
    oColor.rgb = floor(floor(clamp(oColor.rgb, 0.0, 1.0) * 255.0 + 0.5) * n / 256.0) / (n - 1.0); }\n"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_constants_size_matches_std430_256_byte_budget() {
        assert_eq!(std::mem::size_of::<PushConstants>(), PUSH_CONSTANTS_SIZE);
    }

    #[test]
    fn vat_helpers_decode_type_and_3w_count() {
        assert_eq!(vat_type(0x32), VAT_F);
        assert_eq!(vat_count(0x32), 3);
        // Raw count 7 = FLOAT2H (3W): fetches 3 components.
        assert_eq!(vat_type(0x72), VAT_F);
        assert_eq!(vat_count(0x72), 3);
        assert_eq!(vat_count(0x00), 0);
    }

    #[test]
    fn push_glsl_switches_between_push_constant_and_ssbo() {
        assert!(push_glsl(false).starts_with("layout(push_constant, std430) uniform Push"));
        assert!(
            push_glsl(true)
                .starts_with("layout(set = 3, binding = 0, std430) readonly buffer Push")
        );
    }

    #[test]
    fn glsl_fixed_slots_strips_nonuniform_and_sizes_descriptor_arrays() {
        let input = "\
#version 450\n\
#extension GL_EXT_nonuniform_qualifier : require\n\
layout(set = 0, binding = 0) uniform texture2D uTex2D[];\n\
layout(set = 0, binding = 1) uniform sampler uSmp[];\n\
layout(set = 0, binding = 2) uniform textureCube uTexCube[];\n\
layout(set = 0, binding = 3) uniform texture3D uTex3D[];\n\
vec4 x = texture(sampler2D(uTex2D[nonuniformEXT(0u)], uSmp[nonuniformEXT(1u)]), vec2(0.0));\n";
        let rewritten = glsl_fixed_slots(input);
        assert!(!rewritten.contains("GL_EXT_nonuniform_qualifier"));
        assert!(!rewritten.contains("nonuniformEXT"));
        assert!(rewritten.contains("uTex2D[4];"));
        assert!(rewritten.contains("uTexCube[4];"));
        assert!(rewritten.contains("uTex3D[4];"));
        assert!(rewritten.contains("uSmp[5];"));
    }

    #[test]
    fn spv_mark_and_mulz_helpers_behave_as_expected() {
        // Minimal valid 5-word SPIR-V header + OpTypeFloat %1 32.
        let spv = [0x0723_0203u32, 0x0001_0000, 0, 2, 0, (3 << 16) | 22, 1, 32];
        let marked = spv_mark(&spv, 0xA5A5_5A5A).expect("valid SPIR-V should mark");
        assert_eq!(marked.len(), spv.len() + SPV_MARK_WORDS);
        assert_eq!(marked[0], 0x0723_0203);
        assert_eq!(marked[3], 3); // bound incremented
        assert_eq!(marked[marked.len() - 1], 0xA5A5_5A5A);
        // Reject invalid magic or truncated stream.
        assert!(spv_mark(&[0u32; 5], 1).is_none());
        assert!(spv_mark(&[0x0723_0203u32; 4], 1).is_none());

        assert!(mulz_glsl(false).contains("vec4 mulz("));
        assert!(!mulz_glsl(false).contains("vec4 madz("));
        assert!(mulz_glsl(true).contains("vec4 madz("));
        assert!(NVDOT_GLSL.contains("isnan(o)"));
    }
}

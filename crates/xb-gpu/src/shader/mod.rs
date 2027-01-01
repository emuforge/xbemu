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

/// Fragment shader prologue computing W-buffer depth with polygon offset
/// derivatives before any `discard`.
pub const WBUF_CALC_GLSL: &str = "\
  float wRaw = vW + uintBitsToFloat(pc.psc[18]) + uintBitsToFloat(pc.psc[19]) *\n\
      max(abs(dFdx(vW)), abs(dFdy(vW)));\n\
  precise float wN = wRaw * pc.zscale + wRaw * (pc.zscale == uintBitsToFloat(0x33800000u) ||\n\
      pc.zscale == uintBitsToFloat(0x37800000u) ? pc.zscale * pc.zscale : 0.0);\n\
  float wDepth = clamp(wN, 0.0, 1.0);\n";

/// Fragment shader epilogue writing the W-buffer depth to `gl_FragDepth`.
pub const WBUF_STORE_GLSL: &str = "  gl_FragDepth = wDepth;\n";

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

/// GLSL projective texture coordinate divider matching NV2A `q = 0` behavior
/// without generating `NaN`.
pub const NVPROJ_GLSL: &str = "\
vec3 nvproj(vec4 t) {\n\
  float iq = abs(t.w) > 1.0e-30 ? 1.0 / t.w : 3.0e38;\n\
  vec3 p = t.xyz * iq;\n\
  return vec3(clamp(p.xy, -1.0e7, 1.0e7), clamp(p.z, -1.0e30, 1.0e30));\n\
}\n";

/// Emits the `-1/32` subpixel screen-position shift for `v`.
#[must_use]
pub fn subpixel_glsl(v: &str) -> String {
    format!("  {v} = {v} - 0.03125;\n")
}

/// `PushConstants::flags` bit disabling texel-edge snapping (when NV2A
/// hardware antialiasing is active).
pub const TEXEL_EDGE_FLAG: u32 = 4096;

/// `PushConstants::flags` bit marking a flat 2D draw at resolution scale `> 1`.
pub const FLAT2D_FLAG: u32 = 8192;

/// Emits the vertex-shader texel-edge snapping block for screen-space variable
/// `v` and records the pixel shift into `vSnap`.
#[must_use]
pub fn texel_edge_glsl(v: &str) -> String {
    format!(
        "  {{ uint rsc = (pc.flags >> 16) & 255u;\n\
    if (rsc > 1u && (pc.flags & 4096u) == 0u) {{\n\
      vec2 f = fract({v});\n\
      vec2 e = (pc.flags & 8192u) != 0u ?\n\
          vec2(greaterThanEqual(f, vec2(0.46875))) * vec2(lessThan(f, vec2(0.53125))) *\n\
              (f - 0.5 / float(rsc)) :\n\
          vec2(equal(f, vec2(0.5))) * (0.5 - 0.5 / float(rsc));\n\
      vSnap.z = float(all(lessThan(abs(fract({v} * 2.0 + 0.5) - 0.5), vec2(0.001))));\n\
      {v} -= e;\n\
      vSnap.xy = e * float(rsc); }} }}\n"
    )
}

/// Vertex shader flat output declaration for texel-edge snapping metadata.
pub const SNAP_OUT_GLSL: &str = "layout(location = 22) flat out vec4 vSnap;\n";

/// Fragment shader `vSnap` input plus `unsnap` and `snap2d` helpers for 2D
/// draws at resolution scales above 1x.
pub const UNSNAP_GLSL: &str = "\
layout(location = 22) flat in vec4 vSnap;\n\
vec4 unsnap(vec4 t) {\n\
  if ((pc.flags & 8192u) == 0u || (vSnap.x == 0.0 && vSnap.y == 0.0)) return t;\n\
  vec4 dx = dFdx(t), dy = dFdy(t);\n\
  return t - (vSnap.x != 0.0 ? dx * vSnap.x : vec4(0.0)) - (vSnap.y != 0.0 ? dy * vSnap.y : vec4(0.0));\n\
}\n\
vec4 snap2d(uint s, vec4 t) {\n\
  uint rsc = (pc.flags >> 16) & 255u;\n\
  if (rsc <= 1u || (pc.flags & 8192u) == 0u || (pc.flags & (16u << s)) != 0u) return t;\n\
  vec4 dx = dFdx(t), dy = dFdy(t);\n\
  vec2 u = (pc.flags & (1u << s)) != 0u ? vec2(1.0) :\n\
      vec2(textureSize(sampler2D(uTex2D[nonuniformEXT(pc.tex[s] & 0xFFFFu)], uSmp[0]), 0));\n\
  float r = float(rsc);\n\
  vec2 o = (floor(gl_FragCoord.xy / r) + 0.5) * r - gl_FragCoord.xy;\n\
  return t + (length(dx.xy * u) * r >= 0.75 ? dx * o.x : vec4(0.0)) +\n\
             (length(dy.xy * u) * r >= 0.75 ? dy * o.y : vec4(0.0));\n\
}\n";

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

/// Returns the GLSL signed-blend epilogue for `sblend` (`1` = `ADDSIGNED`,
/// `2` = `REVSUBTRACTSIGNED`), or an empty string when `sblend == 0`.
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
        _ => {
            "\
  { ivec4 sv = ivec4(floor(clamp(oColor, 0.0, 1.0) * 255.0 + 0.5));\n\
    ivec4 dv = ivec4(floor(clamp(subpassLoad(uFb), 0.0, 1.0) * 255.0 + 0.5));\n\
    sv -= 256 * (sv >> 7);\n\
    oColor = vec4(clamp(dv - sv, ivec4(0), ivec4(255))) / 255.0; }\n"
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

//! Pure-Rust GLSL 4.50 to SPIR-V 1.3/1.6 compiler.
//!
//! Translates GLSL 4.50 shaders (vertex, fragment, and compute) directly into
//! Vulkan SPIR-V words without external compiler libraries. Supports the
//! preprocessor subset (`#version`, `#extension`, `#define` object and
//! function-like macros, `#undef`, `#if`/`#elif`/`#else`/`#endif`,
//! `#ifdef`/`#ifndef`), `std140`/`std430` interface blocks, push constants,
//! bindless descriptor arrays with `nonuniformEXT`, input attachments,
//! structured control flow, and the GLSL 4.50 built-in functions used across
//! the renderer.

use std::collections::{HashMap, HashSet};

/// Shader pipeline stage for GLSL compilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderStage {
    /// Vertex shader stage (`ExecutionModel::Vertex`).
    Vertex,
    /// Fragment shader stage (`ExecutionModel::Fragment`).
    Fragment,
    /// Compute shader stage (`ExecutionModel::GLCompute`).
    Compute,
}

/// Target Vulkan / SPIR-V environment version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpirvTarget {
    /// Vulkan 1.1 target, emitting SPIR-V 1.3.
    Vulkan11,
    /// Vulkan 1.3 target, emitting SPIR-V 1.6.
    Vulkan13,
}

/// Compiles a GLSL 4.50 shader into Vulkan SPIR-V binary words.
///
/// Preprocesses, parses, type-checks, and lowers `src` for `stage` targeting
/// `target`. For fragment shaders declaring a depth input attachment named
/// `uZ`, the `InputAttachmentIndex` decoration is omitted so dynamic rendering
/// local read maps it to the depth attachment.
pub fn compile_glsl(
    stage: ShaderStage,
    src: &str,
    target: SpirvTarget,
) -> Result<Vec<u32>, String> {
    let pp = preprocess(src)?;
    let tokens = lex(&pp)?;
    let program = Parser::new(tokens).parse_program()?;
    let mut compiler = Compiler::new(stage, target, &program);
    compiler.compile()
}

// ============================================================================
// SPIR-V binary constants (Khronos unified1 specification)
// ============================================================================

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_3: u32 = 0x0001_0300;
const SPV_VERSION_1_6: u32 = 0x0001_0600;

const HLE_IA_DEPTH: u32 = 7;

mod opc {
    pub const EXTENSION: u32 = 10;
    pub const EXT_INST_IMPORT: u32 = 11;
    pub const EXT_INST: u32 = 12;
    pub const MEMORY_MODEL: u32 = 14;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    pub const CAPABILITY: u32 = 17;
    pub const TYPE_VOID: u32 = 19;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_FLOAT: u32 = 22;
    pub const TYPE_VECTOR: u32 = 23;
    pub const TYPE_MATRIX: u32 = 24;
    pub const TYPE_IMAGE: u32 = 25;
    pub const TYPE_SAMPLER: u32 = 26;
    pub const TYPE_SAMPLED_IMAGE: u32 = 27;
    pub const TYPE_ARRAY: u32 = 28;
    pub const TYPE_RUNTIME_ARRAY: u32 = 29;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_POINTER: u32 = 32;
    pub const TYPE_FUNCTION: u32 = 33;
    pub const CONSTANT_TRUE: u32 = 41;
    pub const CONSTANT_FALSE: u32 = 42;
    pub const CONSTANT: u32 = 43;
    pub const CONSTANT_COMPOSITE: u32 = 44;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_PARAMETER: u32 = 55;
    pub const FUNCTION_END: u32 = 56;
    pub const FUNCTION_CALL: u32 = 57;
    pub const VARIABLE: u32 = 59;
    pub const LOAD: u32 = 61;
    pub const STORE: u32 = 62;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const VECTOR_EXTRACT_DYNAMIC: u32 = 77;
    pub const VECTOR_SHUFFLE: u32 = 79;
    pub const COMPOSITE_CONSTRUCT: u32 = 80;
    pub const COMPOSITE_EXTRACT: u32 = 81;
    pub const TRANSPOSE: u32 = 84;
    pub const SAMPLED_IMAGE: u32 = 86;
    pub const IMAGE_SAMPLE_IMPLICIT_LOD: u32 = 87;
    pub const IMAGE_SAMPLE_EXPLICIT_LOD: u32 = 88;
    pub const IMAGE_SAMPLE_PROJ_IMPLICIT_LOD: u32 = 91;
    pub const IMAGE_FETCH: u32 = 95;
    pub const IMAGE_GATHER: u32 = 96;
    pub const IMAGE_READ: u32 = 98;
    pub const IMAGE_WRITE: u32 = 99;
    pub const IMAGE: u32 = 100;
    pub const IMAGE_QUERY_SIZE_LOD: u32 = 103;
    pub const IMAGE_QUERY_SIZE: u32 = 104;
    pub const IMAGE_QUERY_LOD: u32 = 105;
    pub const IMAGE_QUERY_LEVELS: u32 = 106;
    pub const CONVERT_F_TO_U: u32 = 109;
    pub const CONVERT_F_TO_S: u32 = 110;
    pub const CONVERT_S_TO_F: u32 = 111;
    pub const CONVERT_U_TO_F: u32 = 112;
    pub const BITCAST: u32 = 124;
    pub const S_NEGATE: u32 = 126;
    pub const F_NEGATE: u32 = 127;
    pub const I_ADD: u32 = 128;
    pub const F_ADD: u32 = 129;
    pub const I_SUB: u32 = 130;
    pub const F_SUB: u32 = 131;
    pub const I_MUL: u32 = 132;
    pub const F_MUL: u32 = 133;
    pub const U_DIV: u32 = 134;
    pub const S_DIV: u32 = 135;
    pub const F_DIV: u32 = 136;
    pub const U_MOD: u32 = 137;
    pub const S_REM: u32 = 138;
    pub const F_MOD: u32 = 141;
    pub const VECTOR_TIMES_SCALAR: u32 = 142;
    pub const MATRIX_TIMES_SCALAR: u32 = 143;
    pub const VECTOR_TIMES_MATRIX: u32 = 144;
    pub const MATRIX_TIMES_VECTOR: u32 = 145;
    pub const MATRIX_TIMES_MATRIX: u32 = 146;
    pub const DOT: u32 = 148;
    pub const ANY: u32 = 154;
    pub const ALL: u32 = 155;
    pub const IS_NAN: u32 = 156;
    pub const IS_INF: u32 = 157;
    pub const LOGICAL_EQUAL: u32 = 164;
    pub const LOGICAL_NOT_EQUAL: u32 = 165;
    pub const LOGICAL_NOT: u32 = 168;
    pub const SELECT: u32 = 169;
    pub const I_EQUAL: u32 = 170;
    pub const I_NOT_EQUAL: u32 = 171;
    pub const U_GREATER_THAN: u32 = 172;
    pub const S_GREATER_THAN: u32 = 173;
    pub const U_GREATER_THAN_EQUAL: u32 = 174;
    pub const S_GREATER_THAN_EQUAL: u32 = 175;
    pub const U_LESS_THAN: u32 = 176;
    pub const S_LESS_THAN: u32 = 177;
    pub const U_LESS_THAN_EQUAL: u32 = 178;
    pub const S_LESS_THAN_EQUAL: u32 = 179;
    pub const F_ORD_EQUAL: u32 = 180;
    pub const F_UNORD_NOT_EQUAL: u32 = 183;
    pub const F_ORD_LESS_THAN: u32 = 184;
    pub const F_ORD_GREATER_THAN: u32 = 186;
    pub const F_ORD_LESS_THAN_EQUAL: u32 = 188;
    pub const F_ORD_GREATER_THAN_EQUAL: u32 = 190;
    pub const SHIFT_RIGHT_LOGICAL: u32 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u32 = 195;
    pub const SHIFT_LEFT_LOGICAL: u32 = 196;
    pub const BITWISE_OR: u32 = 197;
    pub const BITWISE_XOR: u32 = 198;
    pub const BITWISE_AND: u32 = 199;
    pub const NOT: u32 = 200;
    pub const BIT_FIELD_INSERT: u32 = 201;
    pub const BIT_FIELD_S_EXTRACT: u32 = 202;
    pub const BIT_FIELD_U_EXTRACT: u32 = 203;
    pub const BIT_COUNT: u32 = 205;
    pub const D_PDX: u32 = 207;
    pub const D_PDY: u32 = 208;
    pub const FWIDTH: u32 = 209;
    pub const D_PDX_FINE: u32 = 210;
    pub const D_PDY_FINE: u32 = 211;
    pub const FWIDTH_FINE: u32 = 212;
    pub const D_PDX_COARSE: u32 = 213;
    pub const D_PDY_COARSE: u32 = 214;
    pub const FWIDTH_COARSE: u32 = 215;
    pub const PHI: u32 = 245;
    pub const LOOP_MERGE: u32 = 246;
    pub const SELECTION_MERGE: u32 = 247;
    pub const LABEL: u32 = 248;
    pub const BRANCH: u32 = 249;
    pub const BRANCH_CONDITIONAL: u32 = 250;
    pub const SWITCH: u32 = 251;
    pub const KILL: u32 = 252;
    pub const RETURN: u32 = 253;
    pub const RETURN_VALUE: u32 = 254;
    pub const UNREACHABLE: u32 = 255;
}

mod cap {
    pub const SHADER: u32 = 1;
    pub const SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 29;
    pub const INPUT_ATTACHMENT: u32 = 40;
    pub const IMAGE_QUERY: u32 = 50;
    pub const DERIVATIVE_CONTROL: u32 = 51;
    pub const SHADER_NON_UNIFORM: u32 = 5301;
    pub const RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
    pub const SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5307;
}

mod dec {
    pub const BLOCK: u32 = 2;
    pub const COL_MAJOR: u32 = 5;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const MATRIX_STRIDE: u32 = 7;
    pub const BUILT_IN: u32 = 11;
    pub const NO_PERSPECTIVE: u32 = 13;
    pub const FLAT: u32 = 14;
    pub const INVARIANT: u32 = 18;
    pub const NON_WRITABLE: u32 = 24;
    pub const NON_READABLE: u32 = 25;
    pub const LOCATION: u32 = 30;
    pub const BINDING: u32 = 33;
    pub const DESCRIPTOR_SET: u32 = 34;
    pub const OFFSET: u32 = 35;
    pub const NO_CONTRACTION: u32 = 42;
    pub const INPUT_ATTACHMENT_INDEX: u32 = 43;
    pub const NON_UNIFORM: u32 = 5300;
}

mod builtin {
    pub const POSITION: u32 = 0;
    pub const POINT_SIZE: u32 = 1;
    pub const FRAG_COORD: u32 = 15;
    pub const POINT_COORD: u32 = 16;
    pub const FRONT_FACING: u32 = 17;
    pub const FRAG_DEPTH: u32 = 22;
    pub const WORKGROUP_ID: u32 = 26;
    pub const LOCAL_INVOCATION_ID: u32 = 27;
    pub const GLOBAL_INVOCATION_ID: u32 = 28;
    pub const VERTEX_INDEX: u32 = 42;
}

mod sc {
    pub const UNIFORM_CONSTANT: u32 = 0;
    pub const INPUT: u32 = 1;
    pub const UNIFORM: u32 = 2;
    pub const OUTPUT: u32 = 3;
    pub const PRIVATE: u32 = 6;
    pub const FUNCTION: u32 = 7;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const STORAGE_BUFFER: u32 = 12;
}

mod em {
    pub const VERTEX: u32 = 0;
    pub const FRAGMENT: u32 = 4;
    pub const GL_COMPUTE: u32 = 5;
}

mod emode {
    pub const ORIGIN_UPPER_LEFT: u32 = 7;
    pub const DEPTH_REPLACING: u32 = 12;
    pub const LOCAL_SIZE: u32 = 17;
}

mod dim {
    pub const D2: u32 = 1;
    pub const D3: u32 = 2;
    pub const CUBE: u32 = 3;
    pub const SUBPASS_DATA: u32 = 6;
}

mod img_op {
    pub const BIAS: u32 = 0x01;
    pub const LOD: u32 = 0x02;
    pub const GRAD: u32 = 0x04;
    pub const CONST_OFFSET: u32 = 0x08;
}

mod glsl450 {
    pub const ROUND: u32 = 1;
    pub const ROUND_EVEN: u32 = 2;
    pub const TRUNC: u32 = 3;
    pub const F_ABS: u32 = 4;
    pub const S_ABS: u32 = 5;
    pub const F_SIGN: u32 = 6;
    pub const S_SIGN: u32 = 7;
    pub const FLOOR: u32 = 8;
    pub const CEIL: u32 = 9;
    pub const FRACT: u32 = 10;
    pub const RADIANS: u32 = 11;
    pub const DEGREES: u32 = 12;
    pub const SIN: u32 = 13;
    pub const COS: u32 = 14;
    pub const TAN: u32 = 15;
    pub const ASIN: u32 = 16;
    pub const ACOS: u32 = 17;
    pub const ATAN: u32 = 18;
    pub const SINH: u32 = 19;
    pub const COSH: u32 = 20;
    pub const TANH: u32 = 21;
    pub const ASINH: u32 = 22;
    pub const ACOSH: u32 = 23;
    pub const ATANH: u32 = 24;
    pub const ATAN2: u32 = 25;
    pub const POW: u32 = 26;
    pub const EXP: u32 = 27;
    pub const LOG: u32 = 28;
    pub const EXP2: u32 = 29;
    pub const LOG2: u32 = 30;
    pub const SQRT: u32 = 31;
    pub const INVERSE_SQRT: u32 = 32;
    pub const DETERMINANT: u32 = 33;
    pub const MATRIX_INVERSE: u32 = 34;
    pub const F_MIN: u32 = 37;
    pub const U_MIN: u32 = 38;
    pub const S_MIN: u32 = 39;
    pub const F_MAX: u32 = 40;
    pub const U_MAX: u32 = 41;
    pub const S_MAX: u32 = 42;
    pub const F_CLAMP: u32 = 43;
    pub const U_CLAMP: u32 = 44;
    pub const S_CLAMP: u32 = 45;
    pub const F_MIX: u32 = 46;
    pub const STEP: u32 = 48;
    pub const SMOOTH_STEP: u32 = 49;
    pub const FMA: u32 = 50;
    pub const PACK_SNORM_4X8: u32 = 54;
    pub const PACK_UNORM_4X8: u32 = 55;
    pub const PACK_SNORM_2X16: u32 = 56;
    pub const PACK_UNORM_2X16: u32 = 57;
    pub const PACK_HALF_2X16: u32 = 58;
    pub const UNPACK_SNORM_2X16: u32 = 60;
    pub const UNPACK_UNORM_2X16: u32 = 61;
    pub const UNPACK_HALF_2X16: u32 = 62;
    pub const UNPACK_SNORM_4X8: u32 = 63;
    pub const UNPACK_UNORM_4X8: u32 = 64;
    pub const LENGTH: u32 = 66;
    pub const DISTANCE: u32 = 67;
    pub const CROSS: u32 = 68;
    pub const NORMALIZE: u32 = 69;
    pub const FACE_FORWARD: u32 = 70;
    pub const REFLECT: u32 = 71;
    pub const REFRACT: u32 = 72;
    pub const FIND_I_LSB: u32 = 73;
}

// ============================================================================
// Preprocessor
// ============================================================================

#[derive(Clone, Debug)]
struct MacroDef {
    params: Option<Vec<String>>,
    body: String,
}

fn strip_comments_and_continuations(src: &str) -> Result<String, String> {
    // First remove backslash-newline continuations.
    let mut joined = String::with_capacity(src.len());
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 2;
                continue;
            }
            if i + 2 < bytes.len() && bytes[i + 1] == b'\r' && bytes[i + 2] == b'\n' {
                i += 3;
                continue;
            }
        }
        joined.push(bytes[i] as char);
        i += 1;
    }

    // Strip // and /* */ comments, preserving newlines so line numbers stay accurate.
    let b = joined.as_bytes();
    let mut out = String::with_capacity(joined.len());
    let mut j = 0;
    while j < b.len() {
        if j + 1 < b.len() && b[j] == b'/' && b[j + 1] == b'/' {
            j += 2;
            while j < b.len() && b[j] != b'\n' {
                j += 1;
            }
        } else if j + 1 < b.len() && b[j] == b'/' && b[j + 1] == b'*' {
            j += 2;
            let mut closed = false;
            out.push(' ');
            while j + 1 < b.len() {
                if b[j] == b'*' && b[j + 1] == b'/' {
                    j += 2;
                    closed = true;
                    break;
                }
                if b[j] == b'\n' {
                    out.push('\n');
                }
                j += 1;
            }
            if !closed {
                return Err("unterminated block comment".into());
            }
        } else {
            out.push(b[j] as char);
            j += 1;
        }
    }
    Ok(out)
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn expand_macros(
    input: &str,
    macros: &HashMap<String, MacroDef>,
    hidden: &HashSet<String>,
) -> Result<String, String> {
    if macros.is_empty() {
        return Ok(input.to_string());
    }
    let b = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < b.len() {
        if is_ident_start(b[i]) {
            let start = i;
            i += 1;
            while i < b.len() && is_ident_cont(b[i]) {
                i += 1;
            }
            let ident = &input[start..i];
            if !hidden.contains(ident)
                && let Some(def) = macros.get(ident)
            {
                match &def.params {
                    None => {
                        let mut next_hidden = hidden.clone();
                        next_hidden.insert(ident.to_string());
                        let expanded = expand_macros(&def.body, macros, &next_hidden)?;
                        out.push_str(&expanded);
                        continue;
                    }
                    Some(params) => {
                        let mut k = i;
                        while k < b.len() && (b[k] == b' ' || b[k] == b'\t') {
                            k += 1;
                        }
                        if k < b.len() && b[k] == b'(' {
                            let (args, end_pos) = parse_macro_args(input, k + 1)?;
                            if args.len() != params.len() {
                                return Err(format!(
                                    "macro '{ident}' expected {} arguments, got {}",
                                    params.len(),
                                    args.len()
                                ));
                            }
                            let mut expanded_args = Vec::with_capacity(args.len());
                            for a in args {
                                expanded_args.push(expand_macros(a.trim(), macros, hidden)?);
                            }
                            let substituted = substitute_params(&def.body, params, &expanded_args);
                            let mut next_hidden = hidden.clone();
                            next_hidden.insert(ident.to_string());
                            let expanded = expand_macros(&substituted, macros, &next_hidden)?;
                            out.push_str(&expanded);
                            i = end_pos;
                            continue;
                        }
                    }
                }
            }
            out.push_str(ident);
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    Ok(out)
}

fn parse_macro_args(input: &str, mut i: usize) -> Result<(Vec<String>, usize), String> {
    let b = input.as_bytes();
    let mut args = Vec::new();
    let mut depth = 0usize;
    let mut cur_start = i;
    while i < b.len() {
        match b[i] {
            b'(' => depth += 1,
            b')' => {
                if depth == 0 {
                    let arg = &input[cur_start..i];
                    if !args.is_empty() || !arg.trim().is_empty() {
                        args.push(arg.to_string());
                    }
                    return Ok((args, i + 1));
                }
                depth -= 1;
            }
            b',' if depth == 0 => {
                args.push(input[cur_start..i].to_string());
                cur_start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    Err("unterminated macro invocation".into())
}

fn substitute_params(body: &str, params: &[String], args: &[String]) -> String {
    let b = body.as_bytes();
    let mut out = String::with_capacity(body.len());
    let mut i = 0;
    while i < b.len() {
        if is_ident_start(b[i]) {
            let start = i;
            i += 1;
            while i < b.len() && is_ident_cont(b[i]) {
                i += 1;
            }
            let ident = &body[start..i];
            if let Some(idx) = params.iter().position(|p| p == ident) {
                out.push_str(&args[idx]);
            } else {
                out.push_str(ident);
            }
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    out
}

fn eval_pp_expr(expr: &str, macros: &HashMap<String, MacroDef>) -> Result<i64, String> {
    // First evaluate `defined(X)` and `defined X`, then expand macros.
    let b = expr.as_bytes();
    let mut pre = String::with_capacity(expr.len());
    let mut i = 0;
    while i < b.len() {
        if is_ident_start(b[i]) {
            let start = i;
            i += 1;
            while i < b.len() && is_ident_cont(b[i]) {
                i += 1;
            }
            let ident = &expr[start..i];
            if ident == "defined" {
                while i < b.len() && b[i].is_ascii_whitespace() {
                    i += 1;
                }
                let paren = i < b.len() && b[i] == b'(';
                if paren {
                    i += 1;
                    while i < b.len() && b[i].is_ascii_whitespace() {
                        i += 1;
                    }
                }
                let nstart = i;
                while i < b.len() && is_ident_cont(b[i]) {
                    i += 1;
                }
                let name = &expr[nstart..i];
                if paren {
                    while i < b.len() && b[i].is_ascii_whitespace() {
                        i += 1;
                    }
                    if i < b.len() && b[i] == b')' {
                        i += 1;
                    }
                }
                pre.push(if macros.contains_key(name) { '1' } else { '0' });
            } else {
                pre.push_str(ident);
            }
        } else {
            pre.push(b[i] as char);
            i += 1;
        }
    }
    let expanded = expand_macros(&pre, macros, &HashSet::new())?;
    let mut p = PpExprParser::new(&expanded);
    p.parse_ternary()
}

struct PpExprParser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> PpExprParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { s: s.as_bytes(), i: 0 }
    }

    fn skip_ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn eat(&mut self, lit: &[u8]) -> bool {
        self.skip_ws();
        if self.s[self.i..].starts_with(lit) {
            // Avoid matching `=` when `==` is present, or `|` when `||` is present, etc.
            if lit.len() == 1 {
                let next = self.s.get(self.i + 1).copied();
                match lit[0] {
                    b'|' if next == Some(b'|') => return false,
                    b'&' if next == Some(b'&') => return false,
                    b'<' if next == Some(b'<') || next == Some(b'=') => return false,
                    b'>' if next == Some(b'>') || next == Some(b'=') => return false,
                    b'!' if next == Some(b'=') => return false,
                    _ => {}
                }
            }
            self.i += lit.len();
            true
        } else {
            false
        }
    }

    fn parse_ternary(&mut self) -> Result<i64, String> {
        let c = self.parse_or()?;
        if self.eat(b"?") {
            let t = self.parse_ternary()?;
            if !self.eat(b":") {
                return Err("expected ':' in #if ternary".into());
            }
            let f = self.parse_ternary()?;
            Ok(if c != 0 { t } else { f })
        } else {
            Ok(c)
        }
    }

    fn parse_or(&mut self) -> Result<i64, String> {
        let mut v = self.parse_and()?;
        while self.eat(b"||") {
            let r = self.parse_and()?;
            v = i64::from(v != 0 || r != 0);
        }
        Ok(v)
    }

    fn parse_and(&mut self) -> Result<i64, String> {
        let mut v = self.parse_bitor()?;
        while self.eat(b"&&") {
            let r = self.parse_bitor()?;
            v = i64::from(v != 0 && r != 0);
        }
        Ok(v)
    }

    fn parse_bitor(&mut self) -> Result<i64, String> {
        let mut v = self.parse_bitxor()?;
        while self.eat(b"|") {
            v |= self.parse_bitxor()?;
        }
        Ok(v)
    }

    fn parse_bitxor(&mut self) -> Result<i64, String> {
        let mut v = self.parse_bitand()?;
        while self.eat(b"^") {
            v ^= self.parse_bitand()?;
        }
        Ok(v)
    }

    fn parse_bitand(&mut self) -> Result<i64, String> {
        let mut v = self.parse_eq()?;
        while self.eat(b"&") {
            v &= self.parse_eq()?;
        }
        Ok(v)
    }

    fn parse_eq(&mut self) -> Result<i64, String> {
        let mut v = self.parse_rel()?;
        loop {
            if self.eat(b"==") {
                let r = self.parse_rel()?;
                v = i64::from(v == r);
            } else if self.eat(b"!=") {
                let r = self.parse_rel()?;
                v = i64::from(v != r);
            } else {
                break;
            }
        }
        Ok(v)
    }

    fn parse_rel(&mut self) -> Result<i64, String> {
        let mut v = self.parse_shift()?;
        loop {
            if self.eat(b"<=") {
                v = i64::from(v <= self.parse_shift()?);
            } else if self.eat(b">=") {
                v = i64::from(v >= self.parse_shift()?);
            } else if self.eat(b"<") {
                v = i64::from(v < self.parse_shift()?);
            } else if self.eat(b">") {
                v = i64::from(v > self.parse_shift()?);
            } else {
                break;
            }
        }
        Ok(v)
    }

    fn parse_shift(&mut self) -> Result<i64, String> {
        let mut v = self.parse_add()?;
        loop {
            if self.eat(b"<<") {
                v = v.wrapping_shl(self.parse_add()? as u32);
            } else if self.eat(b">>") {
                v = v.wrapping_shr(self.parse_add()? as u32);
            } else {
                break;
            }
        }
        Ok(v)
    }

    fn parse_add(&mut self) -> Result<i64, String> {
        let mut v = self.parse_mul()?;
        loop {
            if self.eat(b"+") {
                v = v.wrapping_add(self.parse_mul()?);
            } else if self.eat(b"-") {
                v = v.wrapping_sub(self.parse_mul()?);
            } else {
                break;
            }
        }
        Ok(v)
    }

    fn parse_mul(&mut self) -> Result<i64, String> {
        let mut v = self.parse_unary()?;
        loop {
            if self.eat(b"*") {
                v = v.wrapping_mul(self.parse_unary()?);
            } else if self.eat(b"/") {
                let r = self.parse_unary()?;
                v = if r == 0 { 0 } else { v.wrapping_div(r) };
            } else if self.eat(b"%") {
                let r = self.parse_unary()?;
                v = if r == 0 { 0 } else { v.wrapping_rem(r) };
            } else {
                break;
            }
        }
        Ok(v)
    }

    fn parse_unary(&mut self) -> Result<i64, String> {
        if self.eat(b"!") {
            return Ok(i64::from(self.parse_unary()? == 0));
        }
        if self.eat(b"~") {
            return Ok(!self.parse_unary()?);
        }
        if self.eat(b"-") {
            return Ok(self.parse_unary()?.wrapping_neg());
        }
        if self.eat(b"+") {
            return self.parse_unary();
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<i64, String> {
        self.skip_ws();
        if self.eat(b"(") {
            let v = self.parse_ternary()?;
            if !self.eat(b")") {
                return Err("expected ')' in #if expression".into());
            }
            return Ok(v);
        }
        if self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
            let start = self.i;
            while self.i < self.s.len() && is_ident_cont(self.s[self.i]) {
                self.i += 1;
            }
            let raw = std::str::from_utf8(&self.s[start..self.i]).unwrap_or("0");
            let trimmed = raw.trim_end_matches(['u', 'U', 'l', 'L']);
            let val = if let Some(hex) =
                trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X"))
            {
                i64::from_str_radix(hex, 16).unwrap_or(0)
            } else if trimmed.starts_with('0') && trimmed.len() > 1 {
                i64::from_str_radix(&trimmed[1..], 8).unwrap_or(0)
            } else {
                trimmed.parse::<i64>().unwrap_or(0)
            };
            return Ok(val);
        }
        if self.i < self.s.len() && is_ident_start(self.s[self.i]) {
            while self.i < self.s.len() && is_ident_cont(self.s[self.i]) {
                self.i += 1;
            }
            return Ok(0);
        }
        Err("unexpected token in #if expression".into())
    }
}

fn preprocess(src: &str) -> Result<String, String> {
    let cleaned = strip_comments_and_continuations(src)?;
    let mut macros: HashMap<String, MacroDef> = HashMap::new();
    // Each entry: (parent_active, branch_active, any_branch_taken)
    let mut cond_stack: Vec<(bool, bool, bool)> = Vec::new();
    let mut out = String::with_capacity(cleaned.len());

    for line in cleaned.split('\n') {
        let active = cond_stack.last().is_none_or(|c| c.1);
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix('#') {
            let rest = rest.trim_start();
            let dir_end =
                rest.find(|c: char| !c.is_ascii_alphanumeric() && c != '_').unwrap_or(rest.len());
            let dir = &rest[..dir_end];
            let arg = rest[dir_end..].trim();
            match dir {
                "if" => {
                    let parent = active;
                    let taken = parent && eval_pp_expr(arg, &macros)? != 0;
                    cond_stack.push((parent, taken, taken));
                }
                "ifdef" => {
                    let parent = active;
                    let name = arg.split_whitespace().next().unwrap_or("");
                    let taken = parent && macros.contains_key(name);
                    cond_stack.push((parent, taken, taken));
                }
                "ifndef" => {
                    let parent = active;
                    let name = arg.split_whitespace().next().unwrap_or("");
                    let taken = parent && !macros.contains_key(name);
                    cond_stack.push((parent, taken, taken));
                }
                "elif" => {
                    let top = cond_stack.last_mut().ok_or("#elif without #if")?;
                    if top.0 && !top.2 {
                        let taken = eval_pp_expr(arg, &macros)? != 0;
                        top.1 = taken;
                        top.2 = taken;
                    } else {
                        top.1 = false;
                    }
                }
                "else" => {
                    let top = cond_stack.last_mut().ok_or("#else without #if")?;
                    top.1 = top.0 && !top.2;
                    top.2 = true;
                }
                "endif" => {
                    if cond_stack.pop().is_none() {
                        return Err("#endif without #if".into());
                    }
                }
                "define" if active => {
                    let b = arg.as_bytes();
                    let mut i = 0;
                    while i < b.len() && is_ident_cont(b[i]) {
                        i += 1;
                    }
                    let name = arg[..i].to_string();
                    if name.is_empty() {
                        return Err("empty #define name".into());
                    }
                    if i < b.len() && b[i] == b'(' {
                        // Function-like macro (no space between name and '(').
                        let close =
                            arg[i + 1..].find(')').ok_or("unterminated #define parameter list")?
                                + i
                                + 1;
                        let param_str = &arg[i + 1..close];
                        let params: Vec<String> = if param_str.trim().is_empty() {
                            Vec::new()
                        } else {
                            param_str.split(',').map(|s| s.trim().to_string()).collect()
                        };
                        let body = arg[close + 1..].trim().to_string();
                        macros.insert(name, MacroDef { params: Some(params), body });
                    } else {
                        let body = arg[i..].trim().to_string();
                        macros.insert(name, MacroDef { params: None, body });
                    }
                }
                "undef" if active => {
                    let name = arg.split_whitespace().next().unwrap_or("");
                    macros.remove(name);
                }
                "version" | "extension" | "pragma" | "line" | "" => {}
                _ if !active => {}
                other => return Err(format!("unsupported preprocessor directive '#{other}'")),
            }
            out.push('\n');
        } else if active {
            let expanded = expand_macros(line, &macros, &HashSet::new())?;
            out.push_str(&expanded);
            out.push('\n');
        } else {
            out.push('\n');
        }
    }
    if !cond_stack.is_empty() {
        return Err("unterminated #if block".into());
    }
    Ok(out)
}

// ============================================================================
// Lexer
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
enum TokKind {
    Ident(String),
    IntLit(i32),
    UintLit(u32),
    FloatLit(f32),
    // Punctuation
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Semi,
    Comma,
    Dot,
    Question,
    Colon,
    // Operators
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Bang,
    Tilde,
    Amp,
    Pipe,
    Caret,
    Eq,
    Lt,
    Gt,
    PlusPlus,
    MinusMinus,
    Shl,
    Shr,
    Le,
    Ge,
    EqEq,
    BangEq,
    AmpAmp,
    PipePipe,
    CaretCaret,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    PercentEq,
    ShlEq,
    ShrEq,
    AmpEq,
    PipeEq,
    CaretEq,
    Eof,
}

#[derive(Clone, Debug)]
struct Token {
    kind: TokKind,
    line: u32,
}

fn lex(src: &str) -> Result<Vec<Token>, String> {
    let b = src.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0;
    let mut line = 1u32;

    while i < b.len() {
        let c = b[i];
        if c == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if is_ident_start(c) {
            let start = i;
            i += 1;
            while i < b.len() && is_ident_cont(b[i]) {
                i += 1;
            }
            tokens.push(Token { kind: TokKind::Ident(src[start..i].to_string()), line });
            continue;
        }
        if c.is_ascii_digit() || (c == b'.' && i + 1 < b.len() && b[i + 1].is_ascii_digit()) {
            let start = i;
            if c == b'0' && i + 1 < b.len() && (b[i + 1] == b'x' || b[i + 1] == b'X') {
                i += 2;
                while i < b.len() && b[i].is_ascii_hexdigit() {
                    i += 1;
                }
                let hex = &src[start + 2..i];
                let unsigned = if i < b.len() && (b[i] == b'u' || b[i] == b'U') {
                    i += 1;
                    true
                } else {
                    false
                };
                let v = u32::from_str_radix(hex, 16)
                    .map_err(|_| format!("line {line}: invalid hex literal '0x{hex}'"))?;
                let kind = if unsigned { TokKind::UintLit(v) } else { TokKind::IntLit(v as i32) };
                tokens.push(Token { kind, line });
                continue;
            }
            let mut is_float = c == b'.';
            if is_float {
                i += 1;
            }
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if !is_float && i < b.len() && b[i] == b'.' {
                is_float = true;
                i += 1;
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                is_float = true;
                i += 1;
                if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
                    i += 1;
                }
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if is_float {
                let text = &src[start..i];
                if i < b.len() && (b[i] == b'f' || b[i] == b'F') {
                    i += 1;
                }
                let v: f32 = text
                    .parse()
                    .map_err(|_| format!("line {line}: invalid float literal '{text}'"))?;
                tokens.push(Token { kind: TokKind::FloatLit(v), line });
            } else {
                let text = &src[start..i];
                if i < b.len() && (b[i] == b'f' || b[i] == b'F') {
                    i += 1;
                    let v: f32 = text
                        .parse()
                        .map_err(|_| format!("line {line}: invalid float literal '{text}'"))?;
                    tokens.push(Token { kind: TokKind::FloatLit(v), line });
                } else if i < b.len() && (b[i] == b'u' || b[i] == b'U') {
                    i += 1;
                    let v = parse_uint_dec_or_oct(text)
                        .ok_or_else(|| format!("line {line}: invalid uint literal '{text}'"))?;
                    tokens.push(Token { kind: TokKind::UintLit(v), line });
                } else {
                    let v = parse_uint_dec_or_oct(text)
                        .ok_or_else(|| format!("line {line}: invalid int literal '{text}'"))?;
                    tokens.push(Token { kind: TokKind::IntLit(v as i32), line });
                }
            }
            continue;
        }

        // Multi-character operators (3-char, 2-char, 1-char).
        let rem = &b[i..];
        let (kind, len) = if rem.starts_with(b"<<=") {
            (TokKind::ShlEq, 3)
        } else if rem.starts_with(b">>=") {
            (TokKind::ShrEq, 3)
        } else if rem.starts_with(b"++") {
            (TokKind::PlusPlus, 2)
        } else if rem.starts_with(b"--") {
            (TokKind::MinusMinus, 2)
        } else if rem.starts_with(b"<<") {
            (TokKind::Shl, 2)
        } else if rem.starts_with(b">>") {
            (TokKind::Shr, 2)
        } else if rem.starts_with(b"<=") {
            (TokKind::Le, 2)
        } else if rem.starts_with(b">=") {
            (TokKind::Ge, 2)
        } else if rem.starts_with(b"==") {
            (TokKind::EqEq, 2)
        } else if rem.starts_with(b"!=") {
            (TokKind::BangEq, 2)
        } else if rem.starts_with(b"&&") {
            (TokKind::AmpAmp, 2)
        } else if rem.starts_with(b"||") {
            (TokKind::PipePipe, 2)
        } else if rem.starts_with(b"^^") {
            (TokKind::CaretCaret, 2)
        } else if rem.starts_with(b"+=") {
            (TokKind::PlusEq, 2)
        } else if rem.starts_with(b"-=") {
            (TokKind::MinusEq, 2)
        } else if rem.starts_with(b"*=") {
            (TokKind::StarEq, 2)
        } else if rem.starts_with(b"/=") {
            (TokKind::SlashEq, 2)
        } else if rem.starts_with(b"%=") {
            (TokKind::PercentEq, 2)
        } else if rem.starts_with(b"&=") {
            (TokKind::AmpEq, 2)
        } else if rem.starts_with(b"|=") {
            (TokKind::PipeEq, 2)
        } else if rem.starts_with(b"^=") {
            (TokKind::CaretEq, 2)
        } else {
            let k = match c {
                b'(' => TokKind::LParen,
                b')' => TokKind::RParen,
                b'{' => TokKind::LBrace,
                b'}' => TokKind::RBrace,
                b'[' => TokKind::LBracket,
                b']' => TokKind::RBracket,
                b';' => TokKind::Semi,
                b',' => TokKind::Comma,
                b'.' => TokKind::Dot,
                b'?' => TokKind::Question,
                b':' => TokKind::Colon,
                b'+' => TokKind::Plus,
                b'-' => TokKind::Minus,
                b'*' => TokKind::Star,
                b'/' => TokKind::Slash,
                b'%' => TokKind::Percent,
                b'!' => TokKind::Bang,
                b'~' => TokKind::Tilde,
                b'&' => TokKind::Amp,
                b'|' => TokKind::Pipe,
                b'^' => TokKind::Caret,
                b'=' => TokKind::Eq,
                b'<' => TokKind::Lt,
                b'>' => TokKind::Gt,
                _ => return Err(format!("line {line}: unexpected character '{}'", c as char)),
            };
            (k, 1)
        };
        tokens.push(Token { kind, line });
        i += len;
    }

    tokens.push(Token { kind: TokKind::Eof, line });
    Ok(tokens)
}

fn parse_uint_dec_or_oct(s: &str) -> Option<u32> {
    if s.starts_with('0') && s.len() > 1 {
        u32::from_str_radix(&s[1..], 8).ok()
    } else {
        s.parse::<u32>().ok()
    }
}

// ============================================================================
// AST
// ============================================================================

#[derive(Clone, Debug, Default)]
struct LayoutQual {
    location: Option<u32>,
    set: Option<u32>,
    binding: Option<u32>,
    input_attachment_index: Option<u32>,
    std140: bool,
    std430: bool,
    push_constant: bool,
    local_size_x: Option<u32>,
    local_size_y: Option<u32>,
    local_size_z: Option<u32>,
    image_format: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StorageQual {
    None,
    Const,
    In,
    Out,
    InOut,
    Uniform,
    Buffer,
}

#[derive(Clone, Debug, Default)]
struct Qualifiers {
    layout: Option<LayoutQual>,
    storage: Option<StorageQual>,
    flat: bool,
    noperspective: bool,
    readonly: bool,
    writeonly: bool,
    invariant: bool,
    precise: bool,
}

#[derive(Clone, Debug)]
struct TypeSpec {
    name: String,
    array: Option<Option<Box<Expr>>>, // None = non-array, Some(None) = [], Some(Some(e)) = [e]
}

#[derive(Clone, Debug)]
struct FieldDecl {
    ty: TypeSpec,
    name: String,
}

#[derive(Clone, Debug)]
struct VarInit {
    name: String,
    array: Option<Option<Box<Expr>>>,
    init: Option<Expr>,
}

#[derive(Clone, Debug)]
struct ParamDecl {
    qual: StorageQual,
    ty: TypeSpec,
    name: String,
}

#[derive(Clone, Debug)]
struct FuncDecl {
    ret_ty: TypeSpec,
    name: String,
    params: Vec<ParamDecl>,
    body: Option<Vec<Stmt>>,
}

#[derive(Clone, Debug)]
enum TopDecl {
    LayoutOnly(Qualifiers),
    InvariantDecl(String),
    StructDef {
        name: String,
        fields: Vec<FieldDecl>,
    },
    InterfaceBlock {
        qual: Qualifiers,
        block_name: String,
        fields: Vec<FieldDecl>,
        instance: Option<String>,
    },
    GlobalVars {
        qual: Qualifiers,
        ty: TypeSpec,
        vars: Vec<VarInit>,
    },
    Function(FuncDecl),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoopHint {
    None,
    Unroll,
    DontUnroll,
}

#[derive(Clone, Debug)]
enum Stmt {
    Empty,
    Block(Vec<Stmt>),
    VarDecl {
        qual: Qualifiers,
        ty: TypeSpec,
        vars: Vec<VarInit>,
    },
    Expr(Expr),
    If {
        cond: Expr,
        then_br: Box<Stmt>,
        else_br: Option<Box<Stmt>>,
    },
    For {
        hint: LoopHint,
        init: Option<Box<Stmt>>,
        cond: Option<Expr>,
        step: Option<Expr>,
        body: Box<Stmt>,
    },
    While {
        hint: LoopHint,
        cond: Expr,
        body: Box<Stmt>,
    },
    DoWhile {
        hint: LoopHint,
        body: Box<Stmt>,
        cond: Expr,
    },
    Switch {
        expr: Expr,
        arms: Vec<SwitchArm>,
    },
    Break,
    Continue,
    Return(Option<Expr>),
    Discard,
}

#[derive(Clone, Debug)]
struct SwitchArm {
    labels: Vec<Option<Expr>>, // None = default:, Some(e) = case e:
    stmts: Vec<Stmt>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnaryOp {
    Plus,
    Neg,
    Not,
    BitNot,
    PreInc,
    PreDec,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinOp {
    Mul,
    Div,
    Mod,
    Add,
    Sub,
    Shl,
    Shr,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    BitAnd,
    BitXor,
    BitOr,
    LogAnd,
    LogXor,
    LogOr,
    Comma,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AssignOp {
    Assign,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Shl,
    Shr,
    BitAnd,
    BitXor,
    BitOr,
}

#[derive(Clone, Debug)]
enum Expr {
    Bool(bool),
    Int(i32),
    Uint(u32),
    Float(f32),
    Ident(String),
    Unary(UnaryOp, Box<Expr>),
    PostInc(Box<Expr>),
    PostDec(Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    Assign(AssignOp, Box<Expr>, Box<Expr>),
    Index(Box<Expr>, Box<Expr>),
    Field(Box<Expr>, String),
    Call(String, Vec<Expr>),
    ArrayCtor { elem_ty: String, len: Option<Box<Expr>>, args: Vec<Expr> },
}

struct Program {
    decls: Vec<TopDecl>,
}

// ============================================================================
// Parser
// ============================================================================

fn is_builtin_type_name(name: &str) -> bool {
    matches!(
        name,
        "void"
            | "bool"
            | "int"
            | "uint"
            | "float"
            | "vec2"
            | "vec3"
            | "vec4"
            | "ivec2"
            | "ivec3"
            | "ivec4"
            | "uvec2"
            | "uvec3"
            | "uvec4"
            | "bvec2"
            | "bvec3"
            | "bvec4"
            | "mat2"
            | "mat3"
            | "mat4"
            | "mat2x2"
            | "mat2x3"
            | "mat2x4"
            | "mat3x2"
            | "mat3x3"
            | "mat3x4"
            | "mat4x2"
            | "mat4x3"
            | "mat4x4"
            | "sampler"
            | "texture2D"
            | "texture3D"
            | "textureCube"
            | "itexture2D"
            | "itexture3D"
            | "itextureCube"
            | "utexture2D"
            | "utexture3D"
            | "utextureCube"
            | "sampler2D"
            | "sampler3D"
            | "samplerCube"
            | "isampler2D"
            | "isampler3D"
            | "isamplerCube"
            | "usampler2D"
            | "usampler3D"
            | "usamplerCube"
            | "subpassInput"
            | "isubpassInput"
            | "usubpassInput"
            | "image2D"
            | "iimage2D"
            | "uimage2D"
    )
}

fn is_qualifier_keyword(name: &str) -> bool {
    matches!(
        name,
        "layout"
            | "in"
            | "out"
            | "inout"
            | "uniform"
            | "buffer"
            | "const"
            | "flat"
            | "noperspective"
            | "smooth"
            | "readonly"
            | "writeonly"
            | "coherent"
            | "volatile"
            | "restrict"
            | "invariant"
            | "precise"
            | "highp"
            | "mediump"
            | "lowp"
    )
}

fn image_format_code(name: &str) -> Option<u32> {
    match name {
        "rgba32f" => Some(1),
        "rgba16f" => Some(2),
        "r32f" => Some(3),
        "rgba8" => Some(4),
        "rgba8_snorm" => Some(5),
        "rg32f" => Some(6),
        "rg16f" => Some(7),
        "r11f_g11f_b10f" => Some(8),
        "r16f" => Some(9),
        "rgba16" => Some(10),
        "rgb10_a2" => Some(11),
        "rg16" => Some(12),
        "rg8" => Some(13),
        "r16" => Some(14),
        "r8" => Some(15),
        "rgba32i" => Some(21),
        "rgba16i" => Some(22),
        "rgba8i" => Some(23),
        "r32i" => Some(24),
        "rgba32ui" => Some(30),
        "rgba16ui" => Some(31),
        "rgba8ui" => Some(32),
        "r32ui" => Some(33),
        _ => None,
    }
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    struct_names: HashSet<String>,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0, struct_names: HashSet::new() }
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos]
    }

    fn peek_at(&self, offset: usize) -> &Token {
        &self.tokens[(self.pos + offset).min(self.tokens.len() - 1)]
    }

    fn line(&self) -> u32 {
        self.peek().line
    }

    fn next(&mut self) -> Token {
        let t = self.tokens[self.pos].clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        t
    }

    fn check(&self, kind: &TokKind) -> bool {
        &self.peek().kind == kind
    }

    fn check_ident(&self, name: &str) -> bool {
        matches!(&self.peek().kind, TokKind::Ident(s) if s == name)
    }

    fn eat(&mut self, kind: &TokKind) -> bool {
        if self.check(kind) {
            self.next();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokKind) -> Result<(), String> {
        if self.eat(kind) {
            Ok(())
        } else {
            Err(format!("line {}: expected {:?}, found {:?}", self.line(), kind, self.peek().kind))
        }
    }

    fn expect_ident(&mut self) -> Result<String, String> {
        match self.next() {
            Token { kind: TokKind::Ident(s), .. } => Ok(s),
            other => {
                Err(format!("line {}: expected identifier, found {:?}", other.line, other.kind))
            }
        }
    }

    fn is_type_name(&self, name: &str) -> bool {
        is_builtin_type_name(name) || self.struct_names.contains(name)
    }

    fn parse_program(mut self) -> Result<Program, String> {
        let mut decls = Vec::new();
        while !self.check(&TokKind::Eof) {
            if self.eat(&TokKind::Semi) {
                continue;
            }
            decls.push(self.parse_top_decl()?);
        }
        Ok(Program { decls })
    }

    fn parse_qualifiers(&mut self) -> Result<Qualifiers, String> {
        let mut q = Qualifiers::default();
        loop {
            let name = match &self.peek().kind {
                TokKind::Ident(s) if is_qualifier_keyword(s) => s.clone(),
                _ => break,
            };
            self.next();
            match name.as_str() {
                "layout" => {
                    let lq = self.parse_layout_qual()?;
                    q.layout = Some(lq);
                }
                "in" => q.storage = Some(StorageQual::In),
                "out" => q.storage = Some(StorageQual::Out),
                "inout" => q.storage = Some(StorageQual::InOut),
                "uniform" => q.storage = Some(StorageQual::Uniform),
                "buffer" => q.storage = Some(StorageQual::Buffer),
                "const" => q.storage = Some(StorageQual::Const),
                "flat" => q.flat = true,
                "noperspective" => q.noperspective = true,
                "readonly" => q.readonly = true,
                "writeonly" => q.writeonly = true,
                "invariant" => q.invariant = true,
                "precise" => q.precise = true,
                "smooth" | "coherent" | "volatile" | "restrict" | "highp" | "mediump" | "lowp" => {}
                _ => {}
            }
        }
        Ok(q)
    }

    fn parse_layout_qual(&mut self) -> Result<LayoutQual, String> {
        let mut lq = LayoutQual::default();
        self.expect(&TokKind::LParen)?;
        while !self.check(&TokKind::RParen) && !self.check(&TokKind::Eof) {
            let key = self.expect_ident()?;
            let val = if self.eat(&TokKind::Eq) {
                match self.next().kind {
                    TokKind::IntLit(v) => Some(v as u32),
                    TokKind::UintLit(v) => Some(v),
                    other => {
                        return Err(format!(
                            "line {}: expected integer in layout({key} = ...), got {other:?}",
                            self.line()
                        ));
                    }
                }
            } else {
                None
            };
            match key.as_str() {
                "location" => lq.location = val,
                "set" => lq.set = val,
                "binding" => lq.binding = val,
                "input_attachment_index" => lq.input_attachment_index = val,
                "std140" => lq.std140 = true,
                "std430" => lq.std430 = true,
                "push_constant" => lq.push_constant = true,
                "local_size_x" => lq.local_size_x = val,
                "local_size_y" => lq.local_size_y = val,
                "local_size_z" => lq.local_size_z = val,
                fmt => {
                    if let Some(code) = image_format_code(fmt) {
                        lq.image_format = Some(code);
                    }
                }
            }
            if !self.eat(&TokKind::Comma) {
                break;
            }
        }
        self.expect(&TokKind::RParen)?;
        Ok(lq)
    }

    fn parse_array_suffix(&mut self) -> Result<Option<Option<Box<Expr>>>, String> {
        if self.eat(&TokKind::LBracket) {
            if self.eat(&TokKind::RBracket) {
                Ok(Some(None))
            } else {
                let len = self.parse_expr()?;
                self.expect(&TokKind::RBracket)?;
                Ok(Some(Some(Box::new(len))))
            }
        } else {
            Ok(None)
        }
    }

    fn parse_type_spec(&mut self) -> Result<TypeSpec, String> {
        let name = self.expect_ident()?;
        let array = self.parse_array_suffix()?;
        Ok(TypeSpec { name, array })
    }

    fn parse_field_list(&mut self) -> Result<Vec<FieldDecl>, String> {
        self.expect(&TokKind::LBrace)?;
        let mut fields = Vec::new();
        while !self.check(&TokKind::RBrace) && !self.check(&TokKind::Eof) {
            let _q = self.parse_qualifiers()?;
            let base_ty = self.parse_type_spec()?;
            loop {
                let name = self.expect_ident()?;
                let arr = self.parse_array_suffix()?;
                let ty = TypeSpec {
                    name: base_ty.name.clone(),
                    array: arr.or_else(|| base_ty.array.clone()),
                };
                fields.push(FieldDecl { ty, name });
                if !self.eat(&TokKind::Comma) {
                    break;
                }
            }
            self.expect(&TokKind::Semi)?;
        }
        self.expect(&TokKind::RBrace)?;
        Ok(fields)
    }

    fn parse_top_decl(&mut self) -> Result<TopDecl, String> {
        // Standalone `struct Name { ... };`
        if self.check_ident("struct") {
            self.next();
            let name = self.expect_ident()?;
            let fields = self.parse_field_list()?;
            self.struct_names.insert(name.clone());
            self.expect(&TokKind::Semi)?;
            return Ok(TopDecl::StructDef { name, fields });
        }

        let qual = self.parse_qualifiers()?;

        // `layout(local_size_x = 8, local_size_y = 8) in;`
        if self.eat(&TokKind::Semi) {
            return Ok(TopDecl::LayoutOnly(qual));
        }

        // `invariant gl_Position;`
        if qual.invariant && !matches!(&self.peek().kind, TokKind::Ident(s) if self.is_type_name(s))
        {
            let name = self.expect_ident()?;
            self.expect(&TokKind::Semi)?;
            return Ok(TopDecl::InvariantDecl(name));
        }

        // Interface block: `uniform Block { ... } [inst];` or `buffer Block { ... } [inst];`
        if matches!(qual.storage, Some(StorageQual::Uniform | StorageQual::Buffer))
            && matches!(self.peek().kind, TokKind::Ident(_))
            && self.peek_at(1).kind == TokKind::LBrace
        {
            let block_name = self.expect_ident()?;
            let fields = self.parse_field_list()?;
            let instance = if let TokKind::Ident(_) = self.peek().kind {
                Some(self.expect_ident()?)
            } else {
                None
            };
            self.expect(&TokKind::Semi)?;
            return Ok(TopDecl::InterfaceBlock { qual, block_name, fields, instance });
        }

        let ty = self.parse_type_spec()?;
        let name = self.expect_ident()?;

        // Function definition or prototype: `ret name(params) { ... }` or `;`
        if self.check(&TokKind::LParen) {
            self.next();
            let mut params = Vec::new();
            while !self.check(&TokKind::RParen) && !self.check(&TokKind::Eof) {
                let pq = self.parse_qualifiers()?;
                let pty = self.parse_type_spec()?;
                if pty.name == "void" && params.is_empty() && self.check(&TokKind::RParen) {
                    break;
                }
                let pname = if let TokKind::Ident(_) = self.peek().kind {
                    self.expect_ident()?
                } else {
                    String::new()
                };
                let parr = self.parse_array_suffix()?;
                let full_ty = TypeSpec { name: pty.name, array: parr.or(pty.array) };
                params.push(ParamDecl {
                    qual: pq.storage.unwrap_or(StorageQual::In),
                    ty: full_ty,
                    name: pname,
                });
                if !self.eat(&TokKind::Comma) {
                    break;
                }
            }
            self.expect(&TokKind::RParen)?;
            let body =
                if self.eat(&TokKind::Semi) { None } else { Some(self.parse_block_stmts()?) };
            return Ok(TopDecl::Function(FuncDecl { ret_ty: ty, name, params, body }));
        }

        // Global variable(s)
        let vars = self.parse_var_inits_rest(name)?;
        self.expect(&TokKind::Semi)?;
        Ok(TopDecl::GlobalVars { qual, ty, vars })
    }

    fn parse_var_inits_rest(&mut self, first_name: String) -> Result<Vec<VarInit>, String> {
        let mut vars = Vec::new();
        let mut cur_name = first_name;
        loop {
            let array = self.parse_array_suffix()?;
            let init = if self.eat(&TokKind::Eq) { Some(self.parse_assign_expr()?) } else { None };
            vars.push(VarInit { name: cur_name, array, init });
            if !self.eat(&TokKind::Comma) {
                break;
            }
            cur_name = self.expect_ident()?;
        }
        Ok(vars)
    }

    fn parse_block_stmts(&mut self) -> Result<Vec<Stmt>, String> {
        self.expect(&TokKind::LBrace)?;
        let mut stmts = Vec::new();
        while !self.check(&TokKind::RBrace) && !self.check(&TokKind::Eof) {
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&TokKind::RBrace)?;
        Ok(stmts)
    }

    fn parse_loop_attr(&mut self) -> Result<LoopHint, String> {
        let mut hint = LoopHint::None;
        while self.check(&TokKind::LBracket) && self.peek_at(1).kind == TokKind::LBracket {
            self.next();
            self.next();
            while !self.check(&TokKind::RBracket) && !self.check(&TokKind::Eof) {
                let attr = self.expect_ident()?;
                match attr.as_str() {
                    "dont_unroll" => hint = LoopHint::DontUnroll,
                    "unroll" => hint = LoopHint::Unroll,
                    _ => {}
                }
                if !self.eat(&TokKind::Comma) {
                    break;
                }
            }
            self.expect(&TokKind::RBracket)?;
            self.expect(&TokKind::RBracket)?;
        }
        Ok(hint)
    }

    fn starts_local_decl(&self) -> bool {
        let name = match &self.peek().kind {
            TokKind::Ident(s) => s.as_str(),
            _ => return false,
        };
        if is_qualifier_keyword(name) {
            return true;
        }
        if !self.is_type_name(name) {
            return false;
        }
        // Distinguish `Type x` or `Type[N] x` from constructor call `Type(...)` or `Type[N](...)`.
        match &self.peek_at(1).kind {
            TokKind::Ident(_) => true,
            TokKind::LBracket => {
                // Scan past matching `]`.
                let mut depth = 0usize;
                let mut off = 1usize;
                while self.pos + off < self.tokens.len() {
                    match self.peek_at(off).kind {
                        TokKind::LBracket => depth += 1,
                        TokKind::RBracket => {
                            depth -= 1;
                            if depth == 0 {
                                return matches!(self.peek_at(off + 1).kind, TokKind::Ident(_));
                            }
                        }
                        TokKind::Eof => return false,
                        _ => {}
                    }
                    off += 1;
                }
                false
            }
            _ => false,
        }
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        let hint = self.parse_loop_attr()?;
        if self.eat(&TokKind::Semi) {
            return Ok(Stmt::Empty);
        }
        if self.check(&TokKind::LBrace) {
            return Ok(Stmt::Block(self.parse_block_stmts()?));
        }
        if self.check_ident("if") {
            self.next();
            self.expect(&TokKind::LParen)?;
            let cond = self.parse_expr()?;
            self.expect(&TokKind::RParen)?;
            let then_br = Box::new(self.parse_stmt()?);
            let else_br = if self.check_ident("else") {
                self.next();
                Some(Box::new(self.parse_stmt()?))
            } else {
                None
            };
            return Ok(Stmt::If { cond, then_br, else_br });
        }
        if self.check_ident("for") {
            self.next();
            self.expect(&TokKind::LParen)?;
            let init = if self.eat(&TokKind::Semi) {
                None
            } else if self.starts_local_decl() {
                Some(Box::new(self.parse_local_var_decl()?))
            } else {
                let e = self.parse_expr()?;
                self.expect(&TokKind::Semi)?;
                Some(Box::new(Stmt::Expr(e)))
            };
            let cond = if self.check(&TokKind::Semi) { None } else { Some(self.parse_expr()?) };
            self.expect(&TokKind::Semi)?;
            let step = if self.check(&TokKind::RParen) { None } else { Some(self.parse_expr()?) };
            self.expect(&TokKind::RParen)?;
            let body = Box::new(self.parse_stmt()?);
            return Ok(Stmt::For { hint, init, cond, step, body });
        }
        if self.check_ident("while") {
            self.next();
            self.expect(&TokKind::LParen)?;
            let cond = self.parse_expr()?;
            self.expect(&TokKind::RParen)?;
            let body = Box::new(self.parse_stmt()?);
            return Ok(Stmt::While { hint, cond, body });
        }
        if self.check_ident("do") {
            self.next();
            let body = Box::new(self.parse_stmt()?);
            if !self.check_ident("while") {
                return Err(format!("line {}: expected 'while' after 'do'", self.line()));
            }
            self.next();
            self.expect(&TokKind::LParen)?;
            let cond = self.parse_expr()?;
            self.expect(&TokKind::RParen)?;
            self.expect(&TokKind::Semi)?;
            return Ok(Stmt::DoWhile { hint, body, cond });
        }
        if self.check_ident("switch") {
            return self.parse_switch();
        }
        if self.check_ident("break") {
            self.next();
            self.expect(&TokKind::Semi)?;
            return Ok(Stmt::Break);
        }
        if self.check_ident("continue") {
            self.next();
            self.expect(&TokKind::Semi)?;
            return Ok(Stmt::Continue);
        }
        if self.check_ident("discard") {
            self.next();
            self.expect(&TokKind::Semi)?;
            return Ok(Stmt::Discard);
        }
        if self.check_ident("return") {
            self.next();
            let expr = if self.check(&TokKind::Semi) { None } else { Some(self.parse_expr()?) };
            self.expect(&TokKind::Semi)?;
            return Ok(Stmt::Return(expr));
        }
        if self.starts_local_decl() {
            return self.parse_local_var_decl();
        }
        let e = self.parse_expr()?;
        self.expect(&TokKind::Semi)?;
        Ok(Stmt::Expr(e))
    }

    fn parse_local_var_decl(&mut self) -> Result<Stmt, String> {
        let qual = self.parse_qualifiers()?;
        let ty = self.parse_type_spec()?;
        let first_name = self.expect_ident()?;
        let vars = self.parse_var_inits_rest(first_name)?;
        self.expect(&TokKind::Semi)?;
        Ok(Stmt::VarDecl { qual, ty, vars })
    }

    fn parse_switch(&mut self) -> Result<Stmt, String> {
        self.next(); // switch
        self.expect(&TokKind::LParen)?;
        let expr = self.parse_expr()?;
        self.expect(&TokKind::RParen)?;
        self.expect(&TokKind::LBrace)?;
        let mut arms: Vec<SwitchArm> = Vec::new();
        while !self.check(&TokKind::RBrace) && !self.check(&TokKind::Eof) {
            let mut labels = Vec::new();
            while self.check_ident("case") || self.check_ident("default") {
                if self.check_ident("case") {
                    self.next();
                    let val = self.parse_ternary_expr()?;
                    self.expect(&TokKind::Colon)?;
                    labels.push(Some(val));
                } else {
                    self.next();
                    self.expect(&TokKind::Colon)?;
                    labels.push(None);
                }
            }
            if labels.is_empty() {
                return Err(format!(
                    "line {}: expected 'case' or 'default' in switch",
                    self.line()
                ));
            }
            let mut stmts = Vec::new();
            while !self.check(&TokKind::RBrace)
                && !self.check(&TokKind::Eof)
                && !self.check_ident("case")
                && !self.check_ident("default")
            {
                stmts.push(self.parse_stmt()?);
            }
            arms.push(SwitchArm { labels, stmts });
        }
        self.expect(&TokKind::RBrace)?;
        Ok(Stmt::Switch { expr, arms })
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_assign_expr()?;
        while self.eat(&TokKind::Comma) {
            let rhs = self.parse_assign_expr()?;
            lhs = Expr::Binary(BinOp::Comma, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_assign_expr(&mut self) -> Result<Expr, String> {
        let lhs = self.parse_ternary_expr()?;
        let op = match self.peek().kind {
            TokKind::Eq => Some(AssignOp::Assign),
            TokKind::PlusEq => Some(AssignOp::Add),
            TokKind::MinusEq => Some(AssignOp::Sub),
            TokKind::StarEq => Some(AssignOp::Mul),
            TokKind::SlashEq => Some(AssignOp::Div),
            TokKind::PercentEq => Some(AssignOp::Mod),
            TokKind::ShlEq => Some(AssignOp::Shl),
            TokKind::ShrEq => Some(AssignOp::Shr),
            TokKind::AmpEq => Some(AssignOp::BitAnd),
            TokKind::CaretEq => Some(AssignOp::BitXor),
            TokKind::PipeEq => Some(AssignOp::BitOr),
            _ => None,
        };
        if let Some(op) = op {
            self.next();
            let rhs = self.parse_assign_expr()?;
            Ok(Expr::Assign(op, Box::new(lhs), Box::new(rhs)))
        } else {
            Ok(lhs)
        }
    }

    fn parse_ternary_expr(&mut self) -> Result<Expr, String> {
        let cond = self.parse_binary_expr(1)?;
        if self.eat(&TokKind::Question) {
            let then_e = self.parse_expr()?;
            self.expect(&TokKind::Colon)?;
            let else_e = self.parse_assign_expr()?;
            Ok(Expr::Ternary(Box::new(cond), Box::new(then_e), Box::new(else_e)))
        } else {
            Ok(cond)
        }
    }

    fn binop_prec(kind: &TokKind) -> Option<(u8, BinOp)> {
        match kind {
            TokKind::PipePipe => Some((1, BinOp::LogOr)),
            TokKind::CaretCaret => Some((2, BinOp::LogXor)),
            TokKind::AmpAmp => Some((3, BinOp::LogAnd)),
            TokKind::Pipe => Some((4, BinOp::BitOr)),
            TokKind::Caret => Some((5, BinOp::BitXor)),
            TokKind::Amp => Some((6, BinOp::BitAnd)),
            TokKind::EqEq => Some((7, BinOp::Eq)),
            TokKind::BangEq => Some((7, BinOp::Ne)),
            TokKind::Lt => Some((8, BinOp::Lt)),
            TokKind::Le => Some((8, BinOp::Le)),
            TokKind::Gt => Some((8, BinOp::Gt)),
            TokKind::Ge => Some((8, BinOp::Ge)),
            TokKind::Shl => Some((9, BinOp::Shl)),
            TokKind::Shr => Some((9, BinOp::Shr)),
            TokKind::Plus => Some((10, BinOp::Add)),
            TokKind::Minus => Some((10, BinOp::Sub)),
            TokKind::Star => Some((11, BinOp::Mul)),
            TokKind::Slash => Some((11, BinOp::Div)),
            TokKind::Percent => Some((11, BinOp::Mod)),
            _ => None,
        }
    }

    fn parse_binary_expr(&mut self, min_prec: u8) -> Result<Expr, String> {
        let mut lhs = self.parse_unary_expr()?;
        while let Some((prec, op)) = Self::binop_prec(&self.peek().kind) {
            if prec < min_prec {
                break;
            }
            self.next();
            let rhs = self.parse_binary_expr(prec + 1)?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_unary_expr(&mut self) -> Result<Expr, String> {
        let op = match self.peek().kind {
            TokKind::Plus => Some(UnaryOp::Plus),
            TokKind::Minus => Some(UnaryOp::Neg),
            TokKind::Bang => Some(UnaryOp::Not),
            TokKind::Tilde => Some(UnaryOp::BitNot),
            TokKind::PlusPlus => Some(UnaryOp::PreInc),
            TokKind::MinusMinus => Some(UnaryOp::PreDec),
            _ => None,
        };
        if let Some(op) = op {
            self.next();
            let inner = self.parse_unary_expr()?;
            return Ok(Expr::Unary(op, Box::new(inner)));
        }
        self.parse_postfix_expr()
    }

    fn parse_postfix_expr(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_primary_expr()?;
        loop {
            if self.eat(&TokKind::LBracket) {
                let idx = self.parse_expr()?;
                self.expect(&TokKind::RBracket)?;
                expr = Expr::Index(Box::new(expr), Box::new(idx));
            } else if self.eat(&TokKind::Dot) {
                let field = self.expect_ident()?;
                expr = Expr::Field(Box::new(expr), field);
            } else if self.eat(&TokKind::PlusPlus) {
                expr = Expr::PostInc(Box::new(expr));
            } else if self.eat(&TokKind::MinusMinus) {
                expr = Expr::PostDec(Box::new(expr));
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_call_args(&mut self) -> Result<Vec<Expr>, String> {
        self.expect(&TokKind::LParen)?;
        let mut args = Vec::new();
        while !self.check(&TokKind::RParen) && !self.check(&TokKind::Eof) {
            args.push(self.parse_assign_expr()?);
            if !self.eat(&TokKind::Comma) {
                break;
            }
        }
        self.expect(&TokKind::RParen)?;
        Ok(args)
    }

    fn parse_primary_expr(&mut self) -> Result<Expr, String> {
        match self.peek().kind.clone() {
            TokKind::IntLit(v) => {
                self.next();
                Ok(Expr::Int(v))
            }
            TokKind::UintLit(v) => {
                self.next();
                Ok(Expr::Uint(v))
            }
            TokKind::FloatLit(v) => {
                self.next();
                Ok(Expr::Float(v))
            }
            TokKind::LParen => {
                self.next();
                let e = self.parse_expr()?;
                self.expect(&TokKind::RParen)?;
                Ok(e)
            }
            TokKind::Ident(name) => {
                self.next();
                if name == "true" {
                    return Ok(Expr::Bool(true));
                }
                if name == "false" {
                    return Ok(Expr::Bool(false));
                }
                // Array constructor `float[12](...)` or `float[](...)`
                if self.is_type_name(&name) && self.check(&TokKind::LBracket) {
                    let saved = self.pos;
                    let arr = self.parse_array_suffix()?;
                    if self.check(&TokKind::LParen) {
                        let args = self.parse_call_args()?;
                        return Ok(Expr::ArrayCtor { elem_ty: name, len: arr.flatten(), args });
                    }
                    self.pos = saved;
                }
                if self.check(&TokKind::LParen) {
                    let args = self.parse_call_args()?;
                    return Ok(Expr::Call(name, args));
                }
                Ok(Expr::Ident(name))
            }
            other => {
                Err(format!("line {}: unexpected token {:?} in expression", self.line(), other))
            }
        }
    }
}

// ============================================================================
// Type system & Layout
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ScalarTy {
    Bool,
    Int,
    Uint,
    Float,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ImgDim {
    D2,
    D3,
    Cube,
    Subpass,
}

impl ImgDim {
    fn spv_dim(self) -> u32 {
        match self {
            ImgDim::D2 => dim::D2,
            ImgDim::D3 => dim::D3,
            ImgDim::Cube => dim::CUBE,
            ImgDim::Subpass => dim::SUBPASS_DATA,
        }
    }

    fn size_vec_len(self) -> u8 {
        match self {
            ImgDim::D2 | ImgDim::Cube | ImgDim::Subpass => 2,
            ImgDim::D3 => 3,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum LayoutRule {
    None,
    Std140,
    Std430,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Ty {
    Void,
    Scalar(ScalarTy),
    Vec(ScalarTy, u8),
    Mat(u8, u8), // cols, rows (float only)
    Image {
        sampled_ty: ScalarTy,
        dim: ImgDim,
        sampled: u32, // 1 = sampled, 2 = storage/subpass
        format: u32,
    },
    Sampler,
    SampledImage {
        sampled_ty: ScalarTy,
        dim: ImgDim,
    },
    Array {
        elem: Box<Ty>,
        len: u32,
        stride: Option<u32>,
    },
    RuntimeArray {
        elem: Box<Ty>,
        stride: Option<u32>,
    },
    Struct(String),
}

impl Ty {
    fn scalar_ty(&self) -> Option<ScalarTy> {
        match self {
            Ty::Scalar(s) | Ty::Vec(s, _) => Some(*s),
            Ty::Mat(_, _) => Some(ScalarTy::Float),
            _ => None,
        }
    }

    fn vec_len(&self) -> Option<u8> {
        match self {
            Ty::Scalar(_) => Some(1),
            Ty::Vec(_, n) => Some(*n),
            _ => None,
        }
    }

    fn is_vec(&self) -> bool {
        matches!(self, Ty::Vec(_, _))
    }

    fn is_scalar(&self) -> bool {
        matches!(self, Ty::Scalar(_))
    }

    fn with_scalar(&self, s: ScalarTy) -> Ty {
        match self {
            Ty::Scalar(_) => Ty::Scalar(s),
            Ty::Vec(_, n) => Ty::Vec(s, *n),
            _ => Ty::Scalar(s),
        }
    }
}

#[derive(Clone, Debug)]
struct StructInfo {
    fields: Vec<(String, Ty)>,
    is_block: bool,
    layout: LayoutRule,
    readonly: bool,
    writeonly: bool,
    spv_id: Option<u32>,
}

#[derive(Clone, Debug)]
struct Val {
    id: u32,
    ty: Ty,
    nonuniform: bool,
    const_val: Option<ConstVal>,
}

#[derive(Clone, Debug, PartialEq)]
enum ConstVal {
    Bool(bool),
    Int(i32),
    Uint(u32),
    Float(f32),
    Vec(ScalarTy, Vec<ConstVal>),
}

#[derive(Clone, Debug)]
enum LVal {
    Ptr { ptr_id: u32, elem_ty: Ty, storage_class: u32, nonuniform: bool },
    Swizzle { base_ptr: u32, base_ty: Ty, indices: Vec<u32> },
}

#[derive(Clone, Debug)]
struct GlobalVar {
    ptr_id: u32,
    ty: Ty,
    storage_class: u32,
    // For unnamed interface blocks, member lookup maps name -> (global_var_id, member_idx, field_ty, sc)
}

#[derive(Clone, Debug)]
struct BlockMemberAlias {
    block_var_id: u32,
    member_idx: u32,
    field_ty: Ty,
    storage_class: u32,
}

#[derive(Clone, Debug)]
struct FuncSig {
    spv_id: u32,
    ret_ty: Ty,
    params: Vec<(StorageQual, Ty)>,
    defined: bool,
}

// ============================================================================
// SPIR-V Instruction Emitter & Compiler
// ============================================================================

struct Inst {
    opcode: u32,
    words: Vec<u32>,
}

impl Inst {
    fn encode(&self, out: &mut Vec<u32>) {
        let wc = (self.words.len() + 1) as u32;
        out.push((wc << 16) | (self.opcode & 0xFFFF));
        out.extend_from_slice(&self.words);
    }
}

fn encode_string(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let mut words = Vec::with_capacity(bytes.len() / 4 + 1);
    let mut i = 0;
    while i < bytes.len() {
        let mut w = 0u32;
        for b in 0..4 {
            if i + b < bytes.len() {
                w |= u32::from(bytes[i + b]) << (b * 8);
            }
        }
        words.push(w);
        i += 4;
    }
    if bytes.len().is_multiple_of(4) {
        words.push(0);
    }
    words
}

fn round_up(v: u32, align: u32) -> u32 {
    if align <= 1 { v } else { (v + align - 1) & !(align - 1) }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ConstKey {
    Bool(bool),
    Int(i32),
    Uint(u32),
    Float(u32), // f32::to_bits()
    Composite(u32, Vec<u32>),
}

struct FuncBuild {
    spv_id: u32,
    ret_ty: Ty,
    param_ids: Vec<(u32, Ty)>,
    entry_label: u32,
    local_vars: Vec<Inst>,
    body: Vec<Inst>,
    cur_block: u32,
    terminated: bool,
    scopes: Vec<HashMap<String, VarBinding>>,
    break_targets: Vec<u32>,
    continue_targets: Vec<u32>,
    precise_depth: u32,
}

#[derive(Clone, Debug)]
enum VarBinding {
    Local { ptr_id: u32, ty: Ty },
    Const(Val),
}

struct Compiler<'a> {
    stage: ShaderStage,
    target: SpirvTarget,
    program: &'a Program,

    next_id: u32,
    glsl_ext_id: u32,

    capabilities: Vec<u32>,
    cap_set: HashSet<u32>,
    extensions: Vec<String>,
    ext_set: HashSet<String>,

    decorations: Vec<Inst>,
    type_const_global: Vec<Inst>,
    functions_code: Vec<Vec<Inst>>,

    type_cache: HashMap<Ty, u32>,
    ptr_cache: HashMap<(u32, u32), u32>, // (storage_class, pointee_ty_id) -> ptr_ty_id
    fn_ty_cache: HashMap<(u32, Vec<u32>), u32>,
    const_cache: HashMap<ConstKey, u32>,

    structs: HashMap<String, StructInfo>,
    globals: HashMap<String, GlobalVar>,
    block_aliases: HashMap<String, BlockMemberAlias>,
    const_globals: HashMap<String, Val>,
    funcs: HashMap<String, Vec<FuncSig>>,

    // Entry point metadata
    main_id: u32,
    local_size: [u32; 3],
    declared_io: Vec<u32>,
    referenced_globals: Vec<u32>,
    referenced_global_set: HashSet<u32>,
    nonuniform_decorated: HashSet<u32>,

    // Built-in variables created on demand
    per_vertex_var: Option<u32>,
    per_vertex_has_psize: bool,
    invariant_position: bool,
    uses_frag_depth: bool,
    builtin_vars: HashMap<String, (u32, Ty, u32)>, // name -> (var_id, ty, storage_class)
}

impl<'a> Compiler<'a> {
    fn new(stage: ShaderStage, target: SpirvTarget, program: &'a Program) -> Self {
        let mut c = Self {
            stage,
            target,
            program,
            next_id: 1,
            glsl_ext_id: 0,
            capabilities: Vec::new(),
            cap_set: HashSet::new(),
            extensions: Vec::new(),
            ext_set: HashSet::new(),
            decorations: Vec::new(),
            type_const_global: Vec::new(),
            functions_code: Vec::new(),
            type_cache: HashMap::new(),
            ptr_cache: HashMap::new(),
            fn_ty_cache: HashMap::new(),
            const_cache: HashMap::new(),
            structs: HashMap::new(),
            globals: HashMap::new(),
            block_aliases: HashMap::new(),
            const_globals: HashMap::new(),
            funcs: HashMap::new(),
            main_id: 0,
            local_size: [1, 1, 1],
            declared_io: Vec::new(),
            referenced_globals: Vec::new(),
            referenced_global_set: HashSet::new(),
            nonuniform_decorated: HashSet::new(),
            per_vertex_var: None,
            per_vertex_has_psize: false,
            invariant_position: false,
            uses_frag_depth: false,
            builtin_vars: HashMap::new(),
        };
        c.glsl_ext_id = c.alloc_id();
        c.add_cap(cap::SHADER);
        c
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn add_cap(&mut self, c: u32) {
        if self.cap_set.insert(c) {
            self.capabilities.push(c);
        }
        if matches!(
            c,
            cap::SHADER_NON_UNIFORM
                | cap::RUNTIME_DESCRIPTOR_ARRAY
                | cap::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING
        ) && self.target == SpirvTarget::Vulkan11
        {
            self.add_ext("SPV_EXT_descriptor_indexing");
        }
    }

    fn add_ext(&mut self, name: &str) {
        if self.ext_set.insert(name.to_string()) {
            self.extensions.push(name.to_string());
        }
    }

    fn decorate(&mut self, target: u32, decoration: u32, literals: &[u32]) {
        if decoration == dec::NON_UNIFORM && !self.nonuniform_decorated.insert(target) {
            return;
        }
        let mut words = Vec::with_capacity(2 + literals.len());
        words.push(target);
        words.push(decoration);
        words.extend_from_slice(literals);
        self.decorations.push(Inst { opcode: opc::DECORATE, words });
    }

    fn member_decorate(&mut self, struct_id: u32, member: u32, decoration: u32, literals: &[u32]) {
        let mut words = Vec::with_capacity(3 + literals.len());
        words.push(struct_id);
        words.push(member);
        words.push(decoration);
        words.extend_from_slice(literals);
        self.decorations.push(Inst { opcode: opc::MEMBER_DECORATE, words });
    }

    fn mark_global_used(&mut self, var_id: u32) {
        if self.referenced_global_set.insert(var_id) {
            self.referenced_globals.push(var_id);
        }
    }

    // ---- Pre-scan for gl_PointSize / invariant gl_Position / gl_FragDepth ----

    fn prescan(&mut self) {
        for decl in &self.program.decls {
            match decl {
                TopDecl::InvariantDecl(name) if name == "gl_Position" => {
                    self.invariant_position = true;
                }
                TopDecl::Function(f) => {
                    if let Some(body) = &f.body {
                        for s in body {
                            self.prescan_stmt(s);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn prescan_stmt(&mut self, s: &Stmt) {
        match s {
            Stmt::Empty | Stmt::Break | Stmt::Continue | Stmt::Discard => {}
            Stmt::Block(v) => {
                for st in v {
                    self.prescan_stmt(st);
                }
            }
            Stmt::VarDecl { vars, .. } => {
                for vi in vars {
                    if let Some(e) = &vi.init {
                        self.prescan_expr(e);
                    }
                }
            }
            Stmt::Expr(e) | Stmt::Return(Some(e)) => self.prescan_expr(e),
            Stmt::Return(None) => {}
            Stmt::If { cond, then_br, else_br } => {
                self.prescan_expr(cond);
                self.prescan_stmt(then_br);
                if let Some(eb) = else_br {
                    self.prescan_stmt(eb);
                }
            }
            Stmt::For { init, cond, step, body, .. } => {
                if let Some(i) = init {
                    self.prescan_stmt(i);
                }
                if let Some(c) = cond {
                    self.prescan_expr(c);
                }
                if let Some(st) = step {
                    self.prescan_expr(st);
                }
                self.prescan_stmt(body);
            }
            Stmt::While { cond, body, .. } | Stmt::DoWhile { body, cond, .. } => {
                self.prescan_expr(cond);
                self.prescan_stmt(body);
            }
            Stmt::Switch { expr, arms } => {
                self.prescan_expr(expr);
                for arm in arms {
                    for st in &arm.stmts {
                        self.prescan_stmt(st);
                    }
                }
            }
        }
    }

    fn prescan_expr(&mut self, e: &Expr) {
        match e {
            Expr::Ident(s) => {
                if s == "gl_PointSize" {
                    self.per_vertex_has_psize = true;
                } else if s == "gl_FragDepth" {
                    self.uses_frag_depth = true;
                }
            }
            Expr::Unary(_, a) | Expr::PostInc(a) | Expr::PostDec(a) | Expr::Field(a, _) => {
                self.prescan_expr(a);
            }
            Expr::Binary(_, a, b) | Expr::Assign(_, a, b) | Expr::Index(a, b) => {
                self.prescan_expr(a);
                self.prescan_expr(b);
            }
            Expr::Ternary(a, b, c) => {
                self.prescan_expr(a);
                self.prescan_expr(b);
                self.prescan_expr(c);
            }
            Expr::Call(_, args) | Expr::ArrayCtor { args, .. } => {
                for a in args {
                    self.prescan_expr(a);
                }
            }
            Expr::Bool(_) | Expr::Int(_) | Expr::Uint(_) | Expr::Float(_) => {}
        }
    }

    // ---- Type resolution & SPIR-V type emission ----

    fn resolve_type(&self, ts: &TypeSpec, layout: LayoutRule) -> Result<Ty, String> {
        let base = self.resolve_base_type(&ts.name, layout)?;
        match &ts.array {
            None => Ok(base),
            Some(None) => {
                let stride = if layout != LayoutRule::None {
                    Some(self.array_stride(&base, layout)?)
                } else {
                    None
                };
                Ok(Ty::RuntimeArray { elem: Box::new(base), stride })
            }
            Some(Some(len_expr)) => {
                let n = self.eval_const_int(len_expr)?;
                if n <= 0 {
                    return Err(format!("array length must be positive, got {n}"));
                }
                let stride = if layout != LayoutRule::None {
                    Some(self.array_stride(&base, layout)?)
                } else {
                    None
                };
                Ok(Ty::Array { elem: Box::new(base), len: n as u32, stride })
            }
        }
    }

    fn resolve_base_type(&self, name: &str, _layout: LayoutRule) -> Result<Ty, String> {
        let ty = match name {
            "void" => Ty::Void,
            "bool" => Ty::Scalar(ScalarTy::Bool),
            "int" => Ty::Scalar(ScalarTy::Int),
            "uint" => Ty::Scalar(ScalarTy::Uint),
            "float" => Ty::Scalar(ScalarTy::Float),
            "vec2" => Ty::Vec(ScalarTy::Float, 2),
            "vec3" => Ty::Vec(ScalarTy::Float, 3),
            "vec4" => Ty::Vec(ScalarTy::Float, 4),
            "ivec2" => Ty::Vec(ScalarTy::Int, 2),
            "ivec3" => Ty::Vec(ScalarTy::Int, 3),
            "ivec4" => Ty::Vec(ScalarTy::Int, 4),
            "uvec2" => Ty::Vec(ScalarTy::Uint, 2),
            "uvec3" => Ty::Vec(ScalarTy::Uint, 3),
            "uvec4" => Ty::Vec(ScalarTy::Uint, 4),
            "bvec2" => Ty::Vec(ScalarTy::Bool, 2),
            "bvec3" => Ty::Vec(ScalarTy::Bool, 3),
            "bvec4" => Ty::Vec(ScalarTy::Bool, 4),
            "mat2" | "mat2x2" => Ty::Mat(2, 2),
            "mat3" | "mat3x3" => Ty::Mat(3, 3),
            "mat4" | "mat4x4" => Ty::Mat(4, 4),
            "mat2x3" => Ty::Mat(2, 3),
            "mat2x4" => Ty::Mat(2, 4),
            "mat3x2" => Ty::Mat(3, 2),
            "mat3x4" => Ty::Mat(3, 4),
            "mat4x2" => Ty::Mat(4, 2),
            "mat4x3" => Ty::Mat(4, 3),
            "sampler" => Ty::Sampler,
            "texture2D" => {
                Ty::Image { sampled_ty: ScalarTy::Float, dim: ImgDim::D2, sampled: 1, format: 0 }
            }
            "texture3D" => {
                Ty::Image { sampled_ty: ScalarTy::Float, dim: ImgDim::D3, sampled: 1, format: 0 }
            }
            "textureCube" => {
                Ty::Image { sampled_ty: ScalarTy::Float, dim: ImgDim::Cube, sampled: 1, format: 0 }
            }
            "itexture2D" => {
                Ty::Image { sampled_ty: ScalarTy::Int, dim: ImgDim::D2, sampled: 1, format: 0 }
            }
            "itexture3D" => {
                Ty::Image { sampled_ty: ScalarTy::Int, dim: ImgDim::D3, sampled: 1, format: 0 }
            }
            "itextureCube" => {
                Ty::Image { sampled_ty: ScalarTy::Int, dim: ImgDim::Cube, sampled: 1, format: 0 }
            }
            "utexture2D" => {
                Ty::Image { sampled_ty: ScalarTy::Uint, dim: ImgDim::D2, sampled: 1, format: 0 }
            }
            "utexture3D" => {
                Ty::Image { sampled_ty: ScalarTy::Uint, dim: ImgDim::D3, sampled: 1, format: 0 }
            }
            "utextureCube" => {
                Ty::Image { sampled_ty: ScalarTy::Uint, dim: ImgDim::Cube, sampled: 1, format: 0 }
            }
            "sampler2D" => Ty::SampledImage { sampled_ty: ScalarTy::Float, dim: ImgDim::D2 },
            "sampler3D" => Ty::SampledImage { sampled_ty: ScalarTy::Float, dim: ImgDim::D3 },
            "samplerCube" => Ty::SampledImage { sampled_ty: ScalarTy::Float, dim: ImgDim::Cube },
            "isampler2D" => Ty::SampledImage { sampled_ty: ScalarTy::Int, dim: ImgDim::D2 },
            "isampler3D" => Ty::SampledImage { sampled_ty: ScalarTy::Int, dim: ImgDim::D3 },
            "isamplerCube" => Ty::SampledImage { sampled_ty: ScalarTy::Int, dim: ImgDim::Cube },
            "usampler2D" => Ty::SampledImage { sampled_ty: ScalarTy::Uint, dim: ImgDim::D2 },
            "usampler3D" => Ty::SampledImage { sampled_ty: ScalarTy::Uint, dim: ImgDim::D3 },
            "usamplerCube" => Ty::SampledImage { sampled_ty: ScalarTy::Uint, dim: ImgDim::Cube },
            "subpassInput" => Ty::Image {
                sampled_ty: ScalarTy::Float,
                dim: ImgDim::Subpass,
                sampled: 2,
                format: 0,
            },
            "isubpassInput" => {
                Ty::Image { sampled_ty: ScalarTy::Int, dim: ImgDim::Subpass, sampled: 2, format: 0 }
            }
            "usubpassInput" => Ty::Image {
                sampled_ty: ScalarTy::Uint,
                dim: ImgDim::Subpass,
                sampled: 2,
                format: 0,
            },
            "image2D" => {
                Ty::Image { sampled_ty: ScalarTy::Float, dim: ImgDim::D2, sampled: 2, format: 0 }
            }
            "iimage2D" => {
                Ty::Image { sampled_ty: ScalarTy::Int, dim: ImgDim::D2, sampled: 2, format: 0 }
            }
            "uimage2D" => {
                Ty::Image { sampled_ty: ScalarTy::Uint, dim: ImgDim::D2, sampled: 2, format: 0 }
            }
            other if self.structs.contains_key(other) => Ty::Struct(other.to_string()),
            other => return Err(format!("unknown type '{other}'")),
        };
        Ok(ty)
    }

    fn type_align_size(&self, ty: &Ty, layout: LayoutRule) -> Result<(u32, u32), String> {
        match ty {
            Ty::Scalar(_) => Ok((4, 4)),
            Ty::Vec(_, 2) => Ok((8, 8)),
            Ty::Vec(_, 3) => Ok((16, 12)),
            Ty::Vec(_, 4) => Ok((16, 16)),
            Ty::Mat(cols, rows) => {
                let col_align = if *rows == 2 { 8 } else { 16 };
                let stride =
                    if layout == LayoutRule::Std140 { round_up(col_align, 16) } else { col_align };
                Ok((stride, stride * u32::from(*cols)))
            }
            Ty::Array { elem, len, .. } => {
                let (ea, es) = self.type_align_size(elem, layout)?;
                let base_stride = round_up(es, ea);
                let stride = if layout == LayoutRule::Std140 {
                    round_up(base_stride, 16)
                } else {
                    base_stride
                };
                let align = if layout == LayoutRule::Std140 { round_up(ea, 16) } else { ea };
                Ok((align, stride * *len))
            }
            Ty::RuntimeArray { elem, .. } => {
                let (ea, _) = self.type_align_size(elem, layout)?;
                let align = if layout == LayoutRule::Std140 { round_up(ea, 16) } else { ea };
                Ok((align, 0))
            }
            Ty::Struct(name) => {
                let info =
                    self.structs.get(name).ok_or_else(|| format!("unknown struct '{name}'"))?;
                let mut offset = 0u32;
                let mut max_align = 4u32;
                for (_, ft) in &info.fields {
                    let (fa, fs) = self.type_align_size(ft, layout)?;
                    max_align = max_align.max(fa);
                    offset = round_up(offset, fa) + fs;
                }
                if layout == LayoutRule::Std140 {
                    max_align = round_up(max_align, 16);
                }
                Ok((max_align, round_up(offset, max_align)))
            }
            _ => Err(format!("type {ty:?} cannot appear inside a buffer block")),
        }
    }

    fn array_stride(&self, elem: &Ty, layout: LayoutRule) -> Result<u32, String> {
        let (ea, es) = self.type_align_size(elem, layout)?;
        let base_stride = round_up(es, ea);
        Ok(if layout == LayoutRule::Std140 { round_up(base_stride, 16) } else { base_stride })
    }

    fn spv_type(&mut self, ty: &Ty) -> Result<u32, String> {
        if let Some(&id) = self.type_cache.get(ty) {
            return Ok(id);
        }
        let id = match ty {
            Ty::Void => {
                let id = self.alloc_id();
                self.type_const_global.push(Inst { opcode: opc::TYPE_VOID, words: vec![id] });
                id
            }
            Ty::Scalar(ScalarTy::Bool) => {
                let id = self.alloc_id();
                self.type_const_global.push(Inst { opcode: opc::TYPE_BOOL, words: vec![id] });
                id
            }
            Ty::Scalar(ScalarTy::Int) => {
                let id = self.alloc_id();
                self.type_const_global.push(Inst { opcode: opc::TYPE_INT, words: vec![id, 32, 1] });
                id
            }
            Ty::Scalar(ScalarTy::Uint) => {
                let id = self.alloc_id();
                self.type_const_global.push(Inst { opcode: opc::TYPE_INT, words: vec![id, 32, 0] });
                id
            }
            Ty::Scalar(ScalarTy::Float) => {
                let id = self.alloc_id();
                self.type_const_global.push(Inst { opcode: opc::TYPE_FLOAT, words: vec![id, 32] });
                id
            }
            Ty::Vec(s, n) => {
                let elem_id = self.spv_type(&Ty::Scalar(*s))?;
                let id = self.alloc_id();
                self.type_const_global.push(Inst {
                    opcode: opc::TYPE_VECTOR,
                    words: vec![id, elem_id, u32::from(*n)],
                });
                id
            }
            Ty::Mat(cols, rows) => {
                let col_id = self.spv_type(&Ty::Vec(ScalarTy::Float, *rows))?;
                let id = self.alloc_id();
                self.type_const_global.push(Inst {
                    opcode: opc::TYPE_MATRIX,
                    words: vec![id, col_id, u32::from(*cols)],
                });
                id
            }
            Ty::Image { sampled_ty, dim, sampled, format } => {
                if *dim == ImgDim::Subpass {
                    self.add_cap(cap::INPUT_ATTACHMENT);
                }
                let st_id = self.spv_type(&Ty::Scalar(*sampled_ty))?;
                let id = self.alloc_id();
                self.type_const_global.push(Inst {
                    opcode: opc::TYPE_IMAGE,
                    words: vec![id, st_id, dim.spv_dim(), 0, 0, 0, *sampled, *format],
                });
                id
            }
            Ty::Sampler => {
                let id = self.alloc_id();
                self.type_const_global.push(Inst { opcode: opc::TYPE_SAMPLER, words: vec![id] });
                id
            }
            Ty::SampledImage { sampled_ty, dim } => {
                let img_ty =
                    Ty::Image { sampled_ty: *sampled_ty, dim: *dim, sampled: 1, format: 0 };
                let img_id = self.spv_type(&img_ty)?;
                let id = self.alloc_id();
                self.type_const_global
                    .push(Inst { opcode: opc::TYPE_SAMPLED_IMAGE, words: vec![id, img_id] });
                id
            }
            Ty::Array { elem, len, stride } => {
                let elem_id = self.spv_type(elem)?;
                let len_id = self.const_uint(*len)?;
                let id = self.alloc_id();
                self.type_const_global
                    .push(Inst { opcode: opc::TYPE_ARRAY, words: vec![id, elem_id, len_id] });
                if let Some(st) = stride {
                    self.decorate(id, dec::ARRAY_STRIDE, &[*st]);
                }
                id
            }
            Ty::RuntimeArray { elem, stride } => {
                let elem_id = self.spv_type(elem)?;
                let id = self.alloc_id();
                self.type_const_global
                    .push(Inst { opcode: opc::TYPE_RUNTIME_ARRAY, words: vec![id, elem_id] });
                if let Some(st) = stride {
                    self.decorate(id, dec::ARRAY_STRIDE, &[*st]);
                }
                id
            }
            Ty::Struct(name) => {
                let info = self
                    .structs
                    .get(name)
                    .cloned()
                    .ok_or_else(|| format!("unknown struct '{name}'"))?;
                if let Some(id) = info.spv_id {
                    self.type_cache.insert(ty.clone(), id);
                    return Ok(id);
                }
                let mut member_ids = Vec::with_capacity(info.fields.len());
                for (_, ft) in &info.fields {
                    member_ids.push(self.spv_type(ft)?);
                }
                let id = self.alloc_id();
                let mut words = Vec::with_capacity(1 + member_ids.len());
                words.push(id);
                words.extend_from_slice(&member_ids);
                self.type_const_global.push(Inst { opcode: opc::TYPE_STRUCT, words });

                if info.is_block {
                    self.decorate(id, dec::BLOCK, &[]);
                }
                if info.layout != LayoutRule::None {
                    let mut offset = 0u32;
                    for (idx, (_, ft)) in info.fields.iter().enumerate() {
                        let (fa, fs) = self.type_align_size(ft, info.layout)?;
                        offset = round_up(offset, fa);
                        self.member_decorate(id, idx as u32, dec::OFFSET, &[offset]);
                        if let Ty::Mat(_, rows) = ft {
                            let col_align = if *rows == 2 { 8 } else { 16 };
                            let mstride = if info.layout == LayoutRule::Std140 {
                                round_up(col_align, 16)
                            } else {
                                col_align
                            };
                            self.member_decorate(id, idx as u32, dec::COL_MAJOR, &[]);
                            self.member_decorate(id, idx as u32, dec::MATRIX_STRIDE, &[mstride]);
                        }
                        if info.readonly {
                            self.member_decorate(id, idx as u32, dec::NON_WRITABLE, &[]);
                        }
                        if info.writeonly {
                            self.member_decorate(id, idx as u32, dec::NON_READABLE, &[]);
                        }
                        offset += fs;
                    }
                }
                if let Some(slot) = self.structs.get_mut(name) {
                    slot.spv_id = Some(id);
                }
                id
            }
        };
        self.type_cache.insert(ty.clone(), id);
        Ok(id)
    }

    fn spv_ptr_type(&mut self, storage_class: u32, pointee_ty: &Ty) -> Result<u32, String> {
        let pointee_id = self.spv_type(pointee_ty)?;
        self.spv_ptr_type_id(storage_class, pointee_id)
    }

    fn spv_ptr_type_id(&mut self, storage_class: u32, pointee_id: u32) -> Result<u32, String> {
        if let Some(&id) = self.ptr_cache.get(&(storage_class, pointee_id)) {
            return Ok(id);
        }
        let id = self.alloc_id();
        self.type_const_global
            .push(Inst { opcode: opc::TYPE_POINTER, words: vec![id, storage_class, pointee_id] });
        self.ptr_cache.insert((storage_class, pointee_id), id);
        Ok(id)
    }

    fn spv_fn_type(&mut self, ret_id: u32, param_ids: Vec<u32>) -> u32 {
        let key = (ret_id, param_ids.clone());
        if let Some(&id) = self.fn_ty_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        let mut words = Vec::with_capacity(2 + param_ids.len());
        words.push(id);
        words.push(ret_id);
        words.extend_from_slice(&param_ids);
        self.type_const_global.push(Inst { opcode: opc::TYPE_FUNCTION, words });
        self.fn_ty_cache.insert(key, id);
        id
    }

    // ---- Constants ----

    fn const_bool(&mut self, v: bool) -> Result<u32, String> {
        let key = ConstKey::Bool(v);
        if let Some(&id) = self.const_cache.get(&key) {
            return Ok(id);
        }
        let ty_id = self.spv_type(&Ty::Scalar(ScalarTy::Bool))?;
        let id = self.alloc_id();
        let opcode = if v { opc::CONSTANT_TRUE } else { opc::CONSTANT_FALSE };
        self.type_const_global.push(Inst { opcode, words: vec![ty_id, id] });
        self.const_cache.insert(key, id);
        Ok(id)
    }

    fn const_int(&mut self, v: i32) -> Result<u32, String> {
        let key = ConstKey::Int(v);
        if let Some(&id) = self.const_cache.get(&key) {
            return Ok(id);
        }
        let ty_id = self.spv_type(&Ty::Scalar(ScalarTy::Int))?;
        let id = self.alloc_id();
        self.type_const_global
            .push(Inst { opcode: opc::CONSTANT, words: vec![ty_id, id, v as u32] });
        self.const_cache.insert(key, id);
        Ok(id)
    }

    fn const_uint(&mut self, v: u32) -> Result<u32, String> {
        let key = ConstKey::Uint(v);
        if let Some(&id) = self.const_cache.get(&key) {
            return Ok(id);
        }
        let ty_id = self.spv_type(&Ty::Scalar(ScalarTy::Uint))?;
        let id = self.alloc_id();
        self.type_const_global.push(Inst { opcode: opc::CONSTANT, words: vec![ty_id, id, v] });
        self.const_cache.insert(key, id);
        Ok(id)
    }

    fn const_float(&mut self, v: f32) -> Result<u32, String> {
        let bits = v.to_bits();
        let key = ConstKey::Float(bits);
        if let Some(&id) = self.const_cache.get(&key) {
            return Ok(id);
        }
        let ty_id = self.spv_type(&Ty::Scalar(ScalarTy::Float))?;
        let id = self.alloc_id();
        self.type_const_global.push(Inst { opcode: opc::CONSTANT, words: vec![ty_id, id, bits] });
        self.const_cache.insert(key, id);
        Ok(id)
    }

    fn const_composite(&mut self, ty_id: u32, elems: Vec<u32>) -> u32 {
        let key = ConstKey::Composite(ty_id, elems.clone());
        if let Some(&id) = self.const_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        let mut words = Vec::with_capacity(2 + elems.len());
        words.push(ty_id);
        words.push(id);
        words.extend_from_slice(&elems);
        self.type_const_global.push(Inst { opcode: opc::CONSTANT_COMPOSITE, words });
        self.const_cache.insert(key, id);
        id
    }

    fn const_val_to_id(&mut self, cv: &ConstVal) -> Result<u32, String> {
        match cv {
            ConstVal::Bool(b) => self.const_bool(*b),
            ConstVal::Int(i) => self.const_int(*i),
            ConstVal::Uint(u) => self.const_uint(*u),
            ConstVal::Float(f) => self.const_float(*f),
            ConstVal::Vec(s, elems) => {
                let ty_id = self.spv_type(&Ty::Vec(*s, elems.len() as u8))?;
                let mut ids = Vec::with_capacity(elems.len());
                for e in elems {
                    ids.push(self.const_val_to_id(e)?);
                }
                Ok(self.const_composite(ty_id, ids))
            }
        }
    }

    fn eval_const_int(&self, expr: &Expr) -> Result<i32, String> {
        match expr {
            Expr::Int(v) => Ok(*v),
            Expr::Uint(v) => Ok(*v as i32),
            Expr::Ident(name) => {
                if let Some(v) = self.const_globals.get(name) {
                    match v.const_val {
                        Some(ConstVal::Int(i)) => Ok(i),
                        Some(ConstVal::Uint(u)) => Ok(u as i32),
                        _ => Err(format!("constant '{name}' is not an integer")),
                    }
                } else {
                    Err(format!("unknown compile-time integer constant '{name}'"))
                }
            }
            Expr::Unary(UnaryOp::Neg, e) => Ok(self.eval_const_int(e)?.wrapping_neg()),
            Expr::Unary(UnaryOp::Plus, e) => self.eval_const_int(e),
            Expr::Unary(UnaryOp::BitNot, e) => Ok(!self.eval_const_int(e)?),
            Expr::Binary(op, a, b) => {
                let av = self.eval_const_int(a)?;
                let bv = self.eval_const_int(b)?;
                Ok(match op {
                    BinOp::Add => av.wrapping_add(bv),
                    BinOp::Sub => av.wrapping_sub(bv),
                    BinOp::Mul => av.wrapping_mul(bv),
                    BinOp::Div if bv != 0 => av.wrapping_div(bv),
                    BinOp::Mod if bv != 0 => av.wrapping_rem(bv),
                    BinOp::Shl => av.wrapping_shl(bv as u32),
                    BinOp::Shr => av.wrapping_shr(bv as u32),
                    BinOp::BitAnd => av & bv,
                    BinOp::BitOr => av | bv,
                    BinOp::BitXor => av ^ bv,
                    _ => return Err("unsupported operator in constant integer expression".into()),
                })
            }
            _ => Err("expected compile-time constant integer expression".into()),
        }
    }

    fn eval_const_expr(&mut self, expr: &Expr) -> Result<Val, String> {
        match expr {
            Expr::Bool(b) => Ok(Val {
                id: self.const_bool(*b)?,
                ty: Ty::Scalar(ScalarTy::Bool),
                nonuniform: false,
                const_val: Some(ConstVal::Bool(*b)),
            }),
            Expr::Int(v) => Ok(Val {
                id: self.const_int(*v)?,
                ty: Ty::Scalar(ScalarTy::Int),
                nonuniform: false,
                const_val: Some(ConstVal::Int(*v)),
            }),
            Expr::Uint(v) => Ok(Val {
                id: self.const_uint(*v)?,
                ty: Ty::Scalar(ScalarTy::Uint),
                nonuniform: false,
                const_val: Some(ConstVal::Uint(*v)),
            }),
            Expr::Float(v) => Ok(Val {
                id: self.const_float(*v)?,
                ty: Ty::Scalar(ScalarTy::Float),
                nonuniform: false,
                const_val: Some(ConstVal::Float(*v)),
            }),
            Expr::Ident(name) => self
                .const_globals
                .get(name)
                .cloned()
                .ok_or_else(|| format!("unknown constant '{name}'")),
            Expr::Unary(UnaryOp::Neg, e) => {
                let v = self.eval_const_expr(e)?;
                match v.const_val {
                    Some(ConstVal::Int(i)) => {
                        let r = i.wrapping_neg();
                        Ok(Val {
                            id: self.const_int(r)?,
                            ty: Ty::Scalar(ScalarTy::Int),
                            nonuniform: false,
                            const_val: Some(ConstVal::Int(r)),
                        })
                    }
                    Some(ConstVal::Float(f)) => {
                        let r = -f;
                        Ok(Val {
                            id: self.const_float(r)?,
                            ty: Ty::Scalar(ScalarTy::Float),
                            nonuniform: false,
                            const_val: Some(ConstVal::Float(r)),
                        })
                    }
                    _ => Err("unsupported constant negation".into()),
                }
            }
            Expr::Unary(UnaryOp::Plus, e) => self.eval_const_expr(e),
            Expr::Binary(op, a, b) => {
                let av = self.eval_const_expr(a)?;
                let bv = self.eval_const_expr(b)?;
                match (&av.const_val, &bv.const_val) {
                    (Some(ConstVal::Int(x)), Some(ConstVal::Int(y))) => {
                        let r = match op {
                            BinOp::Add => x.wrapping_add(*y),
                            BinOp::Sub => x.wrapping_sub(*y),
                            BinOp::Mul => x.wrapping_mul(*y),
                            BinOp::Div if *y != 0 => x.wrapping_div(*y),
                            BinOp::Mod if *y != 0 => x.wrapping_rem(*y),
                            BinOp::Shl => x.wrapping_shl(*y as u32),
                            BinOp::Shr => x.wrapping_shr(*y as u32),
                            BinOp::BitAnd => x & y,
                            BinOp::BitOr => x | y,
                            BinOp::BitXor => x ^ y,
                            _ => return Err("unsupported constant int binary op".into()),
                        };
                        Ok(Val {
                            id: self.const_int(r)?,
                            ty: Ty::Scalar(ScalarTy::Int),
                            nonuniform: false,
                            const_val: Some(ConstVal::Int(r)),
                        })
                    }
                    (Some(ConstVal::Uint(x)), Some(ConstVal::Uint(y))) => {
                        let r = match op {
                            BinOp::Add => x.wrapping_add(*y),
                            BinOp::Sub => x.wrapping_sub(*y),
                            BinOp::Mul => x.wrapping_mul(*y),
                            BinOp::Div if *y != 0 => x.wrapping_div(*y),
                            BinOp::Mod if *y != 0 => x.wrapping_rem(*y),
                            BinOp::Shl => x.wrapping_shl(*y),
                            BinOp::Shr => x.wrapping_shr(*y),
                            BinOp::BitAnd => x & y,
                            BinOp::BitOr => x | y,
                            BinOp::BitXor => x ^ y,
                            _ => return Err("unsupported constant uint binary op".into()),
                        };
                        Ok(Val {
                            id: self.const_uint(r)?,
                            ty: Ty::Scalar(ScalarTy::Uint),
                            nonuniform: false,
                            const_val: Some(ConstVal::Uint(r)),
                        })
                    }
                    (Some(ConstVal::Float(x)), Some(ConstVal::Float(y))) => {
                        let r = match op {
                            BinOp::Add => x + y,
                            BinOp::Sub => x - y,
                            BinOp::Mul => x * y,
                            BinOp::Div => x / y,
                            _ => return Err("unsupported constant float binary op".into()),
                        };
                        Ok(Val {
                            id: self.const_float(r)?,
                            ty: Ty::Scalar(ScalarTy::Float),
                            nonuniform: false,
                            const_val: Some(ConstVal::Float(r)),
                        })
                    }
                    (Some(ConstVal::Vec(ScalarTy::Float, xs)), Some(ConstVal::Float(y))) => {
                        let mut ids = Vec::with_capacity(xs.len());
                        let mut cvs = Vec::with_capacity(xs.len());
                        for el in xs {
                            let ConstVal::Float(x) = *el else {
                                return Err("non-float lane in float vector constant".into());
                            };
                            let r = match op {
                                BinOp::Add => x + y,
                                BinOp::Sub => x - y,
                                BinOp::Mul => x * y,
                                BinOp::Div => x / y,
                                _ => return Err("unsupported constant float vec binary op".into()),
                            };
                            ids.push(self.const_float(r)?);
                            cvs.push(ConstVal::Float(r));
                        }
                        let ty = Ty::Vec(ScalarTy::Float, xs.len() as u8);
                        let ty_id = self.spv_type(&ty)?;
                        let id = self.const_composite(ty_id, ids);
                        Ok(Val {
                            id,
                            ty,
                            nonuniform: false,
                            const_val: Some(ConstVal::Vec(ScalarTy::Float, cvs)),
                        })
                    }
                    (Some(ConstVal::Float(x)), Some(ConstVal::Vec(ScalarTy::Float, ys))) => {
                        let mut ids = Vec::with_capacity(ys.len());
                        let mut cvs = Vec::with_capacity(ys.len());
                        for el in ys {
                            let ConstVal::Float(y) = *el else {
                                return Err("non-float lane in float vector constant".into());
                            };
                            let r = match op {
                                BinOp::Add => x + y,
                                BinOp::Sub => x - y,
                                BinOp::Mul => x * y,
                                BinOp::Div => x / y,
                                _ => return Err("unsupported constant float vec binary op".into()),
                            };
                            ids.push(self.const_float(r)?);
                            cvs.push(ConstVal::Float(r));
                        }
                        let ty = Ty::Vec(ScalarTy::Float, ys.len() as u8);
                        let ty_id = self.spv_type(&ty)?;
                        let id = self.const_composite(ty_id, ids);
                        Ok(Val {
                            id,
                            ty,
                            nonuniform: false,
                            const_val: Some(ConstVal::Vec(ScalarTy::Float, cvs)),
                        })
                    }
                    (
                        Some(ConstVal::Vec(ScalarTy::Float, xs)),
                        Some(ConstVal::Vec(ScalarTy::Float, ys)),
                    ) if xs.len() == ys.len() => {
                        let mut ids = Vec::with_capacity(xs.len());
                        let mut cvs = Vec::with_capacity(xs.len());
                        for (a_el, b_el) in xs.iter().zip(ys.iter()) {
                            let (ConstVal::Float(x), ConstVal::Float(y)) = (a_el, b_el) else {
                                return Err("non-float lane in float vector constant".into());
                            };
                            let r = match op {
                                BinOp::Add => x + y,
                                BinOp::Sub => x - y,
                                BinOp::Mul => x * y,
                                BinOp::Div => x / y,
                                _ => return Err("unsupported constant float vec binary op".into()),
                            };
                            ids.push(self.const_float(r)?);
                            cvs.push(ConstVal::Float(r));
                        }
                        let ty = Ty::Vec(ScalarTy::Float, xs.len() as u8);
                        let ty_id = self.spv_type(&ty)?;
                        let id = self.const_composite(ty_id, ids);
                        Ok(Val {
                            id,
                            ty,
                            nonuniform: false,
                            const_val: Some(ConstVal::Vec(ScalarTy::Float, cvs)),
                        })
                    }
                    _ => Err("unsupported constant binary expression".into()),
                }
            }
            Expr::ArrayCtor { elem_ty, len, args } => {
                let base = self.resolve_base_type(elem_ty, LayoutRule::None)?;
                let n = match len {
                    Some(le) => self.eval_const_int(le)? as u32,
                    None => args.len() as u32,
                };
                if args.len() as u32 != n {
                    return Err(format!(
                        "array constructor length mismatch: expected {n}, got {}",
                        args.len()
                    ));
                }
                let arr_ty = Ty::Array { elem: Box::new(base.clone()), len: n, stride: None };
                let arr_ty_id = self.spv_type(&arr_ty)?;
                let mut elem_ids = Vec::with_capacity(args.len());
                for a in args {
                    let ev = self.eval_const_expr(a)?;
                    let converted = self.convert_const_val(ev, &base)?;
                    elem_ids.push(converted.id);
                }
                let id = self.const_composite(arr_ty_id, elem_ids);
                Ok(Val { id, ty: arr_ty, nonuniform: false, const_val: None })
            }
            Expr::Call(name, args) => {
                // Vector constant constructors like `vec4(0.0)` or `ivec2(-1, 1)`
                let target_ty = self.resolve_base_type(name, LayoutRule::None)?;
                if let Ty::Vec(sc_ty, n) = target_ty {
                    let mut elems = Vec::new();
                    if args.len() == 1 {
                        let v = self.eval_const_expr(&args[0])?;
                        let sv = self.convert_const_val(v, &Ty::Scalar(sc_ty))?;
                        for _ in 0..n {
                            elems.push(sv.clone());
                        }
                    } else {
                        for a in args {
                            let v = self.eval_const_expr(a)?;
                            elems.push(self.convert_const_val(v, &Ty::Scalar(sc_ty))?);
                        }
                    }
                    if elems.len() != usize::from(n) {
                        return Err("constant vector constructor arity mismatch".into());
                    }
                    let ty_id = self.spv_type(&target_ty)?;
                    let ids: Vec<u32> = elems.iter().map(|e| e.id).collect();
                    let cvs: Option<Vec<ConstVal>> =
                        elems.iter().map(|e| e.const_val.clone()).collect();
                    let id = self.const_composite(ty_id, ids);
                    return Ok(Val {
                        id,
                        ty: target_ty,
                        nonuniform: false,
                        const_val: cvs.map(|v| ConstVal::Vec(sc_ty, v)),
                    });
                }
                Err(format!("unsupported constant call '{name}'"))
            }
            _ => Err("expression is not a compile-time constant".into()),
        }
    }

    fn convert_const_val(&mut self, v: Val, target: &Ty) -> Result<Val, String> {
        if &v.ty == target {
            return Ok(v);
        }
        match (&v.const_val, target) {
            (Some(ConstVal::Int(i)), Ty::Scalar(ScalarTy::Float)) => {
                let f = *i as f32;
                Ok(Val {
                    id: self.const_float(f)?,
                    ty: target.clone(),
                    nonuniform: false,
                    const_val: Some(ConstVal::Float(f)),
                })
            }
            (Some(ConstVal::Uint(u)), Ty::Scalar(ScalarTy::Float)) => {
                let f = *u as f32;
                Ok(Val {
                    id: self.const_float(f)?,
                    ty: target.clone(),
                    nonuniform: false,
                    const_val: Some(ConstVal::Float(f)),
                })
            }
            (Some(ConstVal::Int(i)), Ty::Scalar(ScalarTy::Uint)) => {
                let u = *i as u32;
                Ok(Val {
                    id: self.const_uint(u)?,
                    ty: target.clone(),
                    nonuniform: false,
                    const_val: Some(ConstVal::Uint(u)),
                })
            }
            (Some(ConstVal::Uint(u)), Ty::Scalar(ScalarTy::Int)) => {
                let i = *u as i32;
                Ok(Val {
                    id: self.const_int(i)?,
                    ty: target.clone(),
                    nonuniform: false,
                    const_val: Some(ConstVal::Int(i)),
                })
            }
            _ => Err(format!("cannot convert constant {:?} to {:?}", v.ty, target)),
        }
    }

    // ---- Top-level compilation ----

    fn compile(&mut self) -> Result<Vec<u32>, String> {
        self.prescan();

        // Pass 1: register structs, interface blocks, globals, and function signatures.
        for decl in &self.program.decls {
            match decl {
                TopDecl::LayoutOnly(q) => {
                    if let Some(lq) = &q.layout {
                        if let Some(x) = lq.local_size_x {
                            self.local_size[0] = x;
                        }
                        if let Some(y) = lq.local_size_y {
                            self.local_size[1] = y;
                        }
                        if let Some(z) = lq.local_size_z {
                            self.local_size[2] = z;
                        }
                    }
                }
                TopDecl::InvariantDecl(_) => {}
                TopDecl::StructDef { name, fields } => {
                    let mut resolved = Vec::with_capacity(fields.len());
                    for f in fields {
                        resolved
                            .push((f.name.clone(), self.resolve_type(&f.ty, LayoutRule::None)?));
                    }
                    self.structs.insert(
                        name.clone(),
                        StructInfo {
                            fields: resolved,
                            is_block: false,
                            layout: LayoutRule::None,
                            readonly: false,
                            writeonly: false,
                            spv_id: None,
                        },
                    );
                }
                TopDecl::InterfaceBlock { qual, block_name, fields, instance } => {
                    self.declare_interface_block(qual, block_name, fields, instance.as_deref())?;
                }
                TopDecl::GlobalVars { qual, ty, vars } => {
                    self.declare_global_vars(qual, ty, vars)?;
                }
                TopDecl::Function(f) => {
                    self.register_func_sig(f)?;
                }
            }
        }

        // Pass 2: compile function bodies.
        for decl in &self.program.decls {
            if let TopDecl::Function(f) = decl
                && f.body.is_some()
            {
                self.compile_function(f)?;
            }
        }

        if self.main_id == 0 {
            return Err("shader has no 'main' function".into());
        }

        Ok(self.assemble_module())
    }

    fn declare_interface_block(
        &mut self,
        qual: &Qualifiers,
        block_name: &str,
        fields: &[FieldDecl],
        instance: Option<&str>,
    ) -> Result<(), String> {
        let lq = qual.layout.as_ref();
        let is_push = lq.is_some_and(|l| l.push_constant);
        let is_ssbo = qual.storage == Some(StorageQual::Buffer);
        let layout = if lq.is_some_and(|l| l.std430) {
            LayoutRule::Std430
        } else if lq.is_some_and(|l| l.std140) {
            LayoutRule::Std140
        } else if is_push || is_ssbo {
            LayoutRule::Std430
        } else {
            LayoutRule::Std140
        };

        let mut resolved = Vec::with_capacity(fields.len());
        for f in fields {
            resolved.push((f.name.clone(), self.resolve_type(&f.ty, layout)?));
        }

        // Unique internal struct key to avoid colliding with another block.
        let struct_key = format!("__blk_{block_name}_{}", self.structs.len());
        self.structs.insert(
            struct_key.clone(),
            StructInfo {
                fields: resolved.clone(),
                is_block: true,
                layout,
                readonly: qual.readonly,
                writeonly: qual.writeonly,
                spv_id: None,
            },
        );

        let block_ty = Ty::Struct(struct_key);
        let storage_class = if is_push {
            sc::PUSH_CONSTANT
        } else if is_ssbo {
            sc::STORAGE_BUFFER
        } else {
            sc::UNIFORM
        };
        let ptr_ty_id = self.spv_ptr_type(storage_class, &block_ty)?;
        let var_id = self.alloc_id();
        self.type_const_global
            .push(Inst { opcode: opc::VARIABLE, words: vec![ptr_ty_id, var_id, storage_class] });

        if !is_push && let Some(lq) = lq {
            if let Some(set) = lq.set {
                self.decorate(var_id, dec::DESCRIPTOR_SET, &[set]);
            }
            if let Some(binding) = lq.binding {
                self.decorate(var_id, dec::BINDING, &[binding]);
            }
        }

        if let Some(inst_name) = instance {
            self.globals.insert(
                inst_name.to_string(),
                GlobalVar { ptr_id: var_id, ty: block_ty, storage_class },
            );
        } else {
            // Unnamed block: expose every field directly in global scope.
            for (idx, (fname, fty)) in resolved.into_iter().enumerate() {
                self.block_aliases.insert(
                    fname,
                    BlockMemberAlias {
                        block_var_id: var_id,
                        member_idx: idx as u32,
                        field_ty: fty,
                        storage_class,
                    },
                );
            }
        }
        Ok(())
    }

    fn declare_global_vars(
        &mut self,
        qual: &Qualifiers,
        base_ty: &TypeSpec,
        vars: &[VarInit],
    ) -> Result<(), String> {
        let storage = qual.storage.unwrap_or(StorageQual::None);
        for vi in vars {
            let full_ts = TypeSpec {
                name: base_ty.name.clone(),
                array: vi.array.clone().or_else(|| base_ty.array.clone()),
            };
            let mut ty = self.resolve_type(&full_ts, LayoutRule::None)?;
            // Apply image format from layout qualifier if present.
            if let Some(lq) = &qual.layout
                && let Some(fmt) = lq.image_format
                && let Ty::Image { format, .. } = &mut ty
            {
                *format = fmt;
            }

            if storage == StorageQual::Const {
                let init_expr = vi
                    .init
                    .as_ref()
                    .ok_or_else(|| format!("const '{}' requires an initializer", vi.name))?;
                let val = self.eval_const_expr(init_expr)?;
                let val = self.convert_const_val(val, &ty)?;
                if matches!(ty, Ty::Array { .. }) {
                    // Store constant arrays in a Private variable so dynamic indexing works.
                    let ptr_ty_id = self.spv_ptr_type(sc::PRIVATE, &ty)?;
                    let var_id = self.alloc_id();
                    self.type_const_global.push(Inst {
                        opcode: opc::VARIABLE,
                        words: vec![ptr_ty_id, var_id, sc::PRIVATE, val.id],
                    });
                    self.globals.insert(
                        vi.name.clone(),
                        GlobalVar { ptr_id: var_id, ty, storage_class: sc::PRIVATE },
                    );
                } else {
                    self.const_globals.insert(vi.name.clone(), val);
                }
                continue;
            }

            let spv_sc = match storage {
                StorageQual::In => sc::INPUT,
                StorageQual::Out => sc::OUTPUT,
                StorageQual::Uniform => sc::UNIFORM_CONSTANT,
                StorageQual::None => sc::PRIVATE,
                other => return Err(format!("unsupported global qualifier {other:?}")),
            };

            if matches!(ty, Ty::RuntimeArray { .. }) && spv_sc == sc::UNIFORM_CONSTANT {
                self.add_cap(cap::RUNTIME_DESCRIPTOR_ARRAY);
            }

            let ptr_ty_id = self.spv_ptr_type(spv_sc, &ty)?;
            let var_id = self.alloc_id();
            let mut words = vec![ptr_ty_id, var_id, spv_sc];
            if spv_sc == sc::PRIVATE
                && let Some(init_expr) = &vi.init
            {
                let v = self.eval_const_expr(init_expr)?;
                let v = self.convert_const_val(v, &ty)?;
                words.push(v.id);
            }
            self.type_const_global.push(Inst { opcode: opc::VARIABLE, words });

            if let Some(lq) = &qual.layout {
                if let Some(loc) = lq.location {
                    self.decorate(var_id, dec::LOCATION, &[loc]);
                }
                if let Some(set) = lq.set {
                    self.decorate(var_id, dec::DESCRIPTOR_SET, &[set]);
                }
                if let Some(binding) = lq.binding {
                    self.decorate(var_id, dec::BINDING, &[binding]);
                }
                if let Some(ia) = lq.input_attachment_index {
                    // Omit InputAttachmentIndex on depth subpassInput `uZ` so
                    // dynamic rendering local read maps it to the depth attachment.
                    let is_depth_uz = self.stage == ShaderStage::Fragment
                        && vi.name == "uZ"
                        && ia == HLE_IA_DEPTH
                        && matches!(ty, Ty::Image { dim: ImgDim::Subpass, .. });
                    if !is_depth_uz {
                        self.decorate(var_id, dec::INPUT_ATTACHMENT_INDEX, &[ia]);
                    }
                }
            }
            if qual.flat {
                self.decorate(var_id, dec::FLAT, &[]);
            }
            if qual.noperspective {
                self.decorate(var_id, dec::NO_PERSPECTIVE, &[]);
            }
            if qual.invariant {
                self.decorate(var_id, dec::INVARIANT, &[]);
            }
            if spv_sc == sc::INPUT || spv_sc == sc::OUTPUT {
                self.declared_io.push(var_id);
            }

            self.globals
                .insert(vi.name.clone(), GlobalVar { ptr_id: var_id, ty, storage_class: spv_sc });
        }
        Ok(())
    }

    fn register_func_sig(&mut self, f: &FuncDecl) -> Result<(), String> {
        let ret_ty = self.resolve_type(&f.ret_ty, LayoutRule::None)?;
        let mut params = Vec::with_capacity(f.params.len());
        for p in &f.params {
            params.push((p.qual, self.resolve_type(&p.ty, LayoutRule::None)?));
        }

        if let Some(entry) = self.funcs.get_mut(&f.name)
            && let Some(existing) = entry.iter_mut().find(|s| {
                s.params.len() == params.len()
                    && s.params.iter().zip(&params).all(|(a, b)| a.1 == b.1)
            })
        {
            if f.body.is_some() {
                existing.defined = true;
            }
            return Ok(());
        }

        let spv_id = self.alloc_id();
        if f.name == "main" {
            self.main_id = spv_id;
        }
        self.funcs.entry(f.name.clone()).or_default().push(FuncSig {
            spv_id,
            ret_ty,
            params,
            defined: f.body.is_some(),
        });
        Ok(())
    }

    // ---- Built-in variable access ----

    fn get_per_vertex(&mut self) -> Result<u32, String> {
        if let Some(id) = self.per_vertex_var {
            self.mark_global_used(id);
            return Ok(id);
        }
        let v4_id = self.spv_type(&Ty::Vec(ScalarTy::Float, 4))?;
        let mut member_ids = vec![v4_id];
        if self.per_vertex_has_psize {
            let f_id = self.spv_type(&Ty::Scalar(ScalarTy::Float))?;
            member_ids.push(f_id);
        }
        let st_id = self.alloc_id();
        let mut words = vec![st_id];
        words.extend_from_slice(&member_ids);
        self.type_const_global.push(Inst { opcode: opc::TYPE_STRUCT, words });
        self.decorate(st_id, dec::BLOCK, &[]);
        self.member_decorate(st_id, 0, dec::BUILT_IN, &[builtin::POSITION]);
        if self.invariant_position {
            self.member_decorate(st_id, 0, dec::INVARIANT, &[]);
        }
        if self.per_vertex_has_psize {
            self.member_decorate(st_id, 1, dec::BUILT_IN, &[builtin::POINT_SIZE]);
        }
        let ptr_ty = self.spv_ptr_type_id(sc::OUTPUT, st_id)?;
        let var_id = self.alloc_id();
        self.type_const_global
            .push(Inst { opcode: opc::VARIABLE, words: vec![ptr_ty, var_id, sc::OUTPUT] });
        self.per_vertex_var = Some(var_id);
        self.declared_io.push(var_id);
        self.mark_global_used(var_id);
        Ok(var_id)
    }

    fn get_builtin_var(&mut self, name: &str) -> Result<Option<(u32, Ty, u32)>, String> {
        if let Some(entry) = self.builtin_vars.get(name).cloned() {
            self.mark_global_used(entry.0);
            return Ok(Some(entry));
        }
        let spec = match name {
            "gl_VertexIndex" => (Ty::Scalar(ScalarTy::Int), sc::INPUT, builtin::VERTEX_INDEX),
            "gl_FragCoord" => (Ty::Vec(ScalarTy::Float, 4), sc::INPUT, builtin::FRAG_COORD),
            "gl_FragDepth" => (Ty::Scalar(ScalarTy::Float), sc::OUTPUT, builtin::FRAG_DEPTH),
            "gl_FrontFacing" => (Ty::Scalar(ScalarTy::Bool), sc::INPUT, builtin::FRONT_FACING),
            "gl_PointCoord" => (Ty::Vec(ScalarTy::Float, 2), sc::INPUT, builtin::POINT_COORD),
            "gl_GlobalInvocationID" => {
                (Ty::Vec(ScalarTy::Uint, 3), sc::INPUT, builtin::GLOBAL_INVOCATION_ID)
            }
            "gl_LocalInvocationID" => {
                (Ty::Vec(ScalarTy::Uint, 3), sc::INPUT, builtin::LOCAL_INVOCATION_ID)
            }
            "gl_WorkGroupID" => (Ty::Vec(ScalarTy::Uint, 3), sc::INPUT, builtin::WORKGROUP_ID),
            _ => return Ok(None),
        };
        let (ty, storage_class, bi) = spec;
        let ptr_ty = self.spv_ptr_type(storage_class, &ty)?;
        let var_id = self.alloc_id();
        self.type_const_global
            .push(Inst { opcode: opc::VARIABLE, words: vec![ptr_ty, var_id, storage_class] });
        self.decorate(var_id, dec::BUILT_IN, &[bi]);
        self.declared_io.push(var_id);
        self.mark_global_used(var_id);
        let res = (var_id, ty, storage_class);
        self.builtin_vars.insert(name.to_string(), res.clone());
        Ok(Some(res))
    }

    // ---- Function lowering ----

    fn compile_function(&mut self, f: &FuncDecl) -> Result<(), String> {
        let mut param_tys = Vec::with_capacity(f.params.len());
        for p in &f.params {
            param_tys.push((p.qual, self.resolve_type(&p.ty, LayoutRule::None)?));
        }
        let sig = self
            .funcs
            .get(&f.name)
            .and_then(|list| {
                list.iter().find(|s| {
                    s.params.len() == param_tys.len()
                        && s.params.iter().zip(&param_tys).all(|(a, b)| a.1 == b.1)
                })
            })
            .cloned()
            .ok_or_else(|| format!("missing signature for '{}'", f.name))?;

        let ret_ty_id = self.spv_type(&sig.ret_ty)?;
        let mut spv_param_ty_ids = Vec::with_capacity(sig.params.len());
        for (pq, pt) in &sig.params {
            let pid = if matches!(pq, StorageQual::Out | StorageQual::InOut) {
                self.spv_ptr_type(sc::FUNCTION, pt)?
            } else {
                self.spv_type(pt)?
            };
            spv_param_ty_ids.push(pid);
        }
        let fn_ty_id = self.spv_fn_type(ret_ty_id, spv_param_ty_ids.clone());

        let entry_label = self.alloc_id();
        let mut fb = FuncBuild {
            spv_id: sig.spv_id,
            ret_ty: sig.ret_ty.clone(),
            param_ids: Vec::new(),
            entry_label,
            local_vars: Vec::new(),
            body: Vec::new(),
            cur_block: entry_label,
            terminated: false,
            scopes: vec![HashMap::new()],
            break_targets: Vec::new(),
            continue_targets: Vec::new(),
            precise_depth: 0,
        };

        for (i, p) in f.params.iter().enumerate() {
            let p_id = self.alloc_id();
            let (pq, pt) = &sig.params[i];
            fb.param_ids.push((p_id, pt.clone()));
            if !p.name.is_empty() {
                if matches!(pq, StorageQual::Out | StorageQual::InOut) {
                    fb.scopes[0]
                        .insert(p.name.clone(), VarBinding::Local { ptr_id: p_id, ty: pt.clone() });
                } else {
                    // Copy `in` parameter into a local variable so it can be mutated inside the function.
                    let local_ptr = self.alloc_local(&mut fb, pt)?;
                    fb.body.push(Inst { opcode: opc::STORE, words: vec![local_ptr, p_id] });
                    fb.scopes[0].insert(
                        p.name.clone(),
                        VarBinding::Local { ptr_id: local_ptr, ty: pt.clone() },
                    );
                }
            }
        }

        if let Some(stmts) = &f.body {
            for s in stmts {
                self.emit_stmt(&mut fb, s)?;
            }
        }

        if !fb.terminated {
            if fb.ret_ty == Ty::Void {
                fb.body.push(Inst { opcode: opc::RETURN, words: vec![] });
            } else {
                fb.body.push(Inst { opcode: opc::UNREACHABLE, words: vec![] });
            }
        }

        // Assemble function instructions: OpFunction, OpFunctionParameters, OpLabel, hoisted locals, body, OpFunctionEnd.
        let mut fn_insts = Vec::new();
        fn_insts
            .push(Inst { opcode: opc::FUNCTION, words: vec![ret_ty_id, fb.spv_id, 0, fn_ty_id] });
        for (idx, (p_id, _)) in fb.param_ids.iter().enumerate() {
            fn_insts.push(Inst {
                opcode: opc::FUNCTION_PARAMETER,
                words: vec![spv_param_ty_ids[idx], *p_id],
            });
        }
        fn_insts.push(Inst { opcode: opc::LABEL, words: vec![fb.entry_label] });
        fn_insts.extend(fb.local_vars);
        fn_insts.extend(fb.body);
        fn_insts.push(Inst { opcode: opc::FUNCTION_END, words: vec![] });
        self.functions_code.push(fn_insts);
        Ok(())
    }

    fn alloc_local(&mut self, fb: &mut FuncBuild, ty: &Ty) -> Result<u32, String> {
        let ptr_ty_id = self.spv_ptr_type(sc::FUNCTION, ty)?;
        let var_id = self.alloc_id();
        fb.local_vars
            .push(Inst { opcode: opc::VARIABLE, words: vec![ptr_ty_id, var_id, sc::FUNCTION] });
        Ok(var_id)
    }

    fn start_block(&self, fb: &mut FuncBuild, label: u32) {
        fb.body.push(Inst { opcode: opc::LABEL, words: vec![label] });
        fb.cur_block = label;
        fb.terminated = false;
    }

    fn emit_op(
        &mut self,
        fb: &mut FuncBuild,
        opcode: u32,
        words: Vec<u32>,
        res_id: Option<u32>,
        is_fp_arith: bool,
    ) {
        fb.body.push(Inst { opcode, words });
        if is_fp_arith
            && fb.precise_depth > 0
            && let Some(id) = res_id
        {
            self.decorate(id, dec::NO_CONTRACTION, &[]);
        }
    }

    // ---- Statements ----

    fn emit_stmt(&mut self, fb: &mut FuncBuild, stmt: &Stmt) -> Result<(), String> {
        if fb.terminated {
            return Ok(());
        }
        match stmt {
            Stmt::Empty => Ok(()),
            Stmt::Block(stmts) => {
                fb.scopes.push(HashMap::new());
                for s in stmts {
                    self.emit_stmt(fb, s)?;
                }
                fb.scopes.pop();
                Ok(())
            }
            Stmt::VarDecl { qual, ty, vars } => {
                let is_const = qual.storage == Some(StorageQual::Const);
                if qual.precise {
                    fb.precise_depth += 1;
                }
                for vi in vars {
                    let full_ts = TypeSpec {
                        name: ty.name.clone(),
                        array: vi.array.clone().or_else(|| ty.array.clone()),
                    };
                    let vty = self.resolve_type(&full_ts, LayoutRule::None)?;
                    if is_const {
                        let init = vi.init.as_ref().ok_or_else(|| {
                            format!("local const '{}' needs initializer", vi.name)
                        })?;
                        if !matches!(vty, Ty::Array { .. })
                            && let Ok(cv) = self.eval_const_expr(init)
                            && let Ok(cv) = self.convert_const_val(cv, &vty)
                        {
                            fb.scopes
                                .last_mut()
                                .unwrap()
                                .insert(vi.name.clone(), VarBinding::Const(cv));
                            continue;
                        }
                    }
                    let ptr_id = self.alloc_local(fb, &vty)?;
                    if let Some(init) = &vi.init {
                        let val = self.emit_expr(fb, init)?;
                        let val = self.implicit_convert(fb, val, &vty)?;
                        fb.body.push(Inst { opcode: opc::STORE, words: vec![ptr_id, val.id] });
                    }
                    fb.scopes
                        .last_mut()
                        .unwrap()
                        .insert(vi.name.clone(), VarBinding::Local { ptr_id, ty: vty });
                }
                if qual.precise {
                    fb.precise_depth -= 1;
                }
                Ok(())
            }
            Stmt::Expr(e) => {
                let _ = self.emit_expr(fb, e)?;
                Ok(())
            }
            Stmt::Return(opt_e) => {
                if let Some(e) = opt_e {
                    let val = self.emit_expr(fb, e)?;
                    let ret_ty = fb.ret_ty.clone();
                    let val = self.implicit_convert(fb, val, &ret_ty)?;
                    fb.body.push(Inst { opcode: opc::RETURN_VALUE, words: vec![val.id] });
                } else {
                    fb.body.push(Inst { opcode: opc::RETURN, words: vec![] });
                }
                fb.terminated = true;
                Ok(())
            }
            Stmt::Discard => {
                fb.body.push(Inst { opcode: opc::KILL, words: vec![] });
                fb.terminated = true;
                Ok(())
            }
            Stmt::Break => {
                let target = *fb.break_targets.last().ok_or("'break' outside loop or switch")?;
                fb.body.push(Inst { opcode: opc::BRANCH, words: vec![target] });
                fb.terminated = true;
                Ok(())
            }
            Stmt::Continue => {
                let target = *fb.continue_targets.last().ok_or("'continue' outside loop")?;
                fb.body.push(Inst { opcode: opc::BRANCH, words: vec![target] });
                fb.terminated = true;
                Ok(())
            }
            Stmt::If { cond, then_br, else_br } => {
                let cv = self.emit_expr(fb, cond)?;
                let cv = self.ensure_bool(fb, cv)?;
                let then_bb = self.alloc_id();
                let merge_bb = self.alloc_id();
                let else_bb = if else_br.is_some() { self.alloc_id() } else { merge_bb };

                fb.body.push(Inst { opcode: opc::SELECTION_MERGE, words: vec![merge_bb, 0] });
                fb.body.push(Inst {
                    opcode: opc::BRANCH_CONDITIONAL,
                    words: vec![cv.id, then_bb, else_bb],
                });

                self.start_block(fb, then_bb);
                self.emit_stmt(fb, then_br)?;
                let then_falls = !fb.terminated;
                if then_falls {
                    fb.body.push(Inst { opcode: opc::BRANCH, words: vec![merge_bb] });
                }

                let else_falls = if let Some(eb) = else_br {
                    self.start_block(fb, else_bb);
                    self.emit_stmt(fb, eb)?;
                    let falls = !fb.terminated;
                    if falls {
                        fb.body.push(Inst { opcode: opc::BRANCH, words: vec![merge_bb] });
                    }
                    falls
                } else {
                    true
                };

                self.start_block(fb, merge_bb);
                if !then_falls && !else_falls {
                    fb.body.push(Inst { opcode: opc::UNREACHABLE, words: vec![] });
                    fb.terminated = true;
                }
                Ok(())
            }
            Stmt::For { hint, init, cond, step, body } => {
                fb.scopes.push(HashMap::new());
                if let Some(init_s) = init {
                    self.emit_stmt(fb, init_s)?;
                }
                self.emit_loop(fb, *hint, cond.as_ref(), step.as_ref(), body)?;
                fb.scopes.pop();
                Ok(())
            }
            Stmt::While { hint, cond, body } => self.emit_loop(fb, *hint, Some(cond), None, body),
            Stmt::DoWhile { hint, body, cond } => {
                let header_bb = self.alloc_id();
                let body_bb = self.alloc_id();
                let cont_bb = self.alloc_id();
                let merge_bb = self.alloc_id();
                let lc = match hint {
                    LoopHint::None => 0,
                    LoopHint::Unroll => 1,
                    LoopHint::DontUnroll => 2,
                };
                fb.body.push(Inst { opcode: opc::BRANCH, words: vec![header_bb] });
                self.start_block(fb, header_bb);
                fb.body.push(Inst { opcode: opc::LOOP_MERGE, words: vec![merge_bb, cont_bb, lc] });
                fb.body.push(Inst { opcode: opc::BRANCH, words: vec![body_bb] });

                self.start_block(fb, body_bb);
                fb.break_targets.push(merge_bb);
                fb.continue_targets.push(cont_bb);
                self.emit_stmt(fb, body)?;
                fb.break_targets.pop();
                fb.continue_targets.pop();
                if !fb.terminated {
                    fb.body.push(Inst { opcode: opc::BRANCH, words: vec![cont_bb] });
                }

                self.start_block(fb, cont_bb);
                let cv = self.emit_expr(fb, cond)?;
                let cv = self.ensure_bool(fb, cv)?;
                fb.body.push(Inst {
                    opcode: opc::BRANCH_CONDITIONAL,
                    words: vec![cv.id, header_bb, merge_bb],
                });
                self.start_block(fb, merge_bb);
                Ok(())
            }
            Stmt::Switch { expr, arms } => {
                let sv = self.emit_expr(fb, expr)?;
                if !matches!(sv.ty, Ty::Scalar(ScalarTy::Int | ScalarTy::Uint)) {
                    return Err("switch selector must be an integer".into());
                }
                let merge_bb = self.alloc_id();
                let mut arm_bbs = Vec::with_capacity(arms.len());
                for _ in arms {
                    arm_bbs.push(self.alloc_id());
                }
                let mut default_bb = merge_bb;
                let mut switch_words = vec![sv.id, 0]; // placeholder for default_bb
                for (i, arm) in arms.iter().enumerate() {
                    for lbl in &arm.labels {
                        match lbl {
                            None => default_bb = arm_bbs[i],
                            Some(le) => {
                                let c = self.eval_const_int(le)? as u32;
                                switch_words.push(c);
                                switch_words.push(arm_bbs[i]);
                            }
                        }
                    }
                }
                switch_words[1] = default_bb;

                fb.body.push(Inst { opcode: opc::SELECTION_MERGE, words: vec![merge_bb, 0] });
                fb.body.push(Inst { opcode: opc::SWITCH, words: switch_words });

                fb.break_targets.push(merge_bb);
                for (i, arm) in arms.iter().enumerate() {
                    self.start_block(fb, arm_bbs[i]);
                    for s in &arm.stmts {
                        self.emit_stmt(fb, s)?;
                    }
                    if !fb.terminated {
                        let next_bb = if i + 1 < arm_bbs.len() { arm_bbs[i + 1] } else { merge_bb };
                        fb.body.push(Inst { opcode: opc::BRANCH, words: vec![next_bb] });
                    }
                }
                fb.break_targets.pop();
                self.start_block(fb, merge_bb);
                Ok(())
            }
        }
    }

    fn emit_loop(
        &mut self,
        fb: &mut FuncBuild,
        hint: LoopHint,
        cond: Option<&Expr>,
        step: Option<&Expr>,
        body: &Stmt,
    ) -> Result<(), String> {
        let header_bb = self.alloc_id();
        let cond_bb = self.alloc_id();
        let body_bb = self.alloc_id();
        let cont_bb = self.alloc_id();
        let merge_bb = self.alloc_id();
        let lc = match hint {
            LoopHint::None => 0,
            LoopHint::Unroll => 1,
            LoopHint::DontUnroll => 2,
        };

        fb.body.push(Inst { opcode: opc::BRANCH, words: vec![header_bb] });
        self.start_block(fb, header_bb);
        fb.body.push(Inst { opcode: opc::LOOP_MERGE, words: vec![merge_bb, cont_bb, lc] });
        fb.body.push(Inst { opcode: opc::BRANCH, words: vec![cond_bb] });

        self.start_block(fb, cond_bb);
        if let Some(c) = cond {
            let cv = self.emit_expr(fb, c)?;
            let cv = self.ensure_bool(fb, cv)?;
            fb.body.push(Inst {
                opcode: opc::BRANCH_CONDITIONAL,
                words: vec![cv.id, body_bb, merge_bb],
            });
        } else {
            fb.body.push(Inst { opcode: opc::BRANCH, words: vec![body_bb] });
        }

        self.start_block(fb, body_bb);
        fb.break_targets.push(merge_bb);
        fb.continue_targets.push(cont_bb);
        self.emit_stmt(fb, body)?;
        fb.break_targets.pop();
        fb.continue_targets.pop();
        if !fb.terminated {
            fb.body.push(Inst { opcode: opc::BRANCH, words: vec![cont_bb] });
        }

        self.start_block(fb, cont_bb);
        if let Some(st) = step {
            let _ = self.emit_expr(fb, st)?;
        }
        if !fb.terminated {
            fb.body.push(Inst { opcode: opc::BRANCH, words: vec![header_bb] });
        }

        self.start_block(fb, merge_bb);
        Ok(())
    }

    // ---- LValue resolution & loading/storing ----

    fn emit_lval(&mut self, fb: &mut FuncBuild, expr: &Expr) -> Result<LVal, String> {
        match expr {
            Expr::Ident(name) => {
                // Local scope search (innermost to outermost)
                for scope in fb.scopes.iter().rev() {
                    if let Some(binding) = scope.get(name) {
                        return match binding {
                            VarBinding::Local { ptr_id, ty } => Ok(LVal::Ptr {
                                ptr_id: *ptr_id,
                                elem_ty: ty.clone(),
                                storage_class: sc::FUNCTION,
                                nonuniform: false,
                            }),
                            VarBinding::Const(_) => Err(format!("cannot assign to const '{name}'")),
                        };
                    }
                }
                // Built-in gl_Position / gl_PointSize
                if name == "gl_Position" {
                    let pv = self.get_per_vertex()?;
                    let idx0 = self.const_int(0)?;
                    let elem_ty = Ty::Vec(ScalarTy::Float, 4);
                    let ptr_ty = self.spv_ptr_type(sc::OUTPUT, &elem_ty)?;
                    let ptr_id = self.alloc_id();
                    fb.body.push(Inst {
                        opcode: opc::ACCESS_CHAIN,
                        words: vec![ptr_ty, ptr_id, pv, idx0],
                    });
                    return Ok(LVal::Ptr {
                        ptr_id,
                        elem_ty,
                        storage_class: sc::OUTPUT,
                        nonuniform: false,
                    });
                }
                if name == "gl_PointSize" {
                    let pv = self.get_per_vertex()?;
                    let idx1 = self.const_int(1)?;
                    let elem_ty = Ty::Scalar(ScalarTy::Float);
                    let ptr_ty = self.spv_ptr_type(sc::OUTPUT, &elem_ty)?;
                    let ptr_id = self.alloc_id();
                    fb.body.push(Inst {
                        opcode: opc::ACCESS_CHAIN,
                        words: vec![ptr_ty, ptr_id, pv, idx1],
                    });
                    return Ok(LVal::Ptr {
                        ptr_id,
                        elem_ty,
                        storage_class: sc::OUTPUT,
                        nonuniform: false,
                    });
                }
                // Other built-ins
                if let Some((var_id, ty, storage_class)) = self.get_builtin_var(name)? {
                    return Ok(LVal::Ptr {
                        ptr_id: var_id,
                        elem_ty: ty,
                        storage_class,
                        nonuniform: false,
                    });
                }
                // Unnamed block member alias
                if let Some(alias) = self.block_aliases.get(name).cloned() {
                    self.mark_global_used(alias.block_var_id);
                    let idx = self.const_int(alias.member_idx as i32)?;
                    let ptr_ty = self.spv_ptr_type(alias.storage_class, &alias.field_ty)?;
                    let ptr_id = self.alloc_id();
                    fb.body.push(Inst {
                        opcode: opc::ACCESS_CHAIN,
                        words: vec![ptr_ty, ptr_id, alias.block_var_id, idx],
                    });
                    return Ok(LVal::Ptr {
                        ptr_id,
                        elem_ty: alias.field_ty,
                        storage_class: alias.storage_class,
                        nonuniform: false,
                    });
                }
                // Global variable
                if let Some(g) = self.globals.get(name).cloned() {
                    self.mark_global_used(g.ptr_id);
                    return Ok(LVal::Ptr {
                        ptr_id: g.ptr_id,
                        elem_ty: g.ty,
                        storage_class: g.storage_class,
                        nonuniform: false,
                    });
                }
                Err(format!("unknown variable '{name}'"))
            }
            Expr::Field(base, field) => {
                let base_lv = self.emit_lval(fb, base)?;
                match base_lv {
                    LVal::Ptr { ptr_id, elem_ty, storage_class, nonuniform } => match &elem_ty {
                        Ty::Struct(sname) => {
                            let info = self
                                .structs
                                .get(sname)
                                .cloned()
                                .ok_or_else(|| format!("unknown struct '{sname}'"))?;
                            let (idx, (_, fty)) = info
                                .fields
                                .iter()
                                .enumerate()
                                .find(|(_, (fnm, _))| fnm == field)
                                .ok_or_else(|| format!("no field '{field}' on struct '{sname}'"))?;
                            let idx_id = self.const_int(idx as i32)?;
                            let ptr_ty = self.spv_ptr_type(storage_class, fty)?;
                            let res = self.alloc_id();
                            fb.body.push(Inst {
                                opcode: opc::ACCESS_CHAIN,
                                words: vec![ptr_ty, res, ptr_id, idx_id],
                            });
                            if nonuniform {
                                self.decorate(res, dec::NON_UNIFORM, &[]);
                            }
                            Ok(LVal::Ptr {
                                ptr_id: res,
                                elem_ty: fty.clone(),
                                storage_class,
                                nonuniform,
                            })
                        }
                        Ty::Vec(s, n) => {
                            let swz = parse_swizzle(field, *n)?;
                            if swz.len() == 1 {
                                let idx_id = self.const_int(swz[0] as i32)?;
                                let fty = Ty::Scalar(*s);
                                let ptr_ty = self.spv_ptr_type(storage_class, &fty)?;
                                let res = self.alloc_id();
                                fb.body.push(Inst {
                                    opcode: opc::ACCESS_CHAIN,
                                    words: vec![ptr_ty, res, ptr_id, idx_id],
                                });
                                Ok(LVal::Ptr {
                                    ptr_id: res,
                                    elem_ty: fty,
                                    storage_class,
                                    nonuniform,
                                })
                            } else {
                                Ok(LVal::Swizzle {
                                    base_ptr: ptr_id,
                                    base_ty: elem_ty,
                                    indices: swz,
                                })
                            }
                        }
                        _ => Err(format!("cannot access field '.{field}' on {elem_ty:?}")),
                    },
                    LVal::Swizzle { base_ptr, base_ty, indices } => {
                        let swz = parse_swizzle(field, indices.len() as u8)?;
                        let mapped: Vec<u32> =
                            swz.into_iter().map(|i| indices[i as usize]).collect();
                        Ok(LVal::Swizzle { base_ptr, base_ty, indices: mapped })
                    }
                }
            }
            Expr::Index(base, idx_expr) => {
                let base_lv = self.emit_lval(fb, base)?;
                let idx_val = self.emit_expr(fb, idx_expr)?;
                if !matches!(idx_val.ty, Ty::Scalar(ScalarTy::Int | ScalarTy::Uint)) {
                    return Err("array/vector index must be integer".into());
                }
                match base_lv {
                    LVal::Ptr { ptr_id, elem_ty, storage_class, nonuniform } => {
                        let out_ty = match &elem_ty {
                            Ty::Array { elem, .. } | Ty::RuntimeArray { elem, .. } => {
                                (**elem).clone()
                            }
                            Ty::Vec(s, _) => Ty::Scalar(*s),
                            Ty::Mat(_, rows) => Ty::Vec(ScalarTy::Float, *rows),
                            _ => return Err(format!("cannot index into {elem_ty:?}")),
                        };
                        let is_nonuniform = nonuniform || idx_val.nonuniform;
                        if storage_class == sc::UNIFORM_CONSTANT && idx_val.const_val.is_none() {
                            self.add_cap(cap::SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING);
                            if is_nonuniform {
                                self.add_cap(cap::SHADER_NON_UNIFORM);
                                self.add_cap(cap::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
                            }
                        }
                        let ptr_ty = self.spv_ptr_type(storage_class, &out_ty)?;
                        let res = self.alloc_id();
                        fb.body.push(Inst {
                            opcode: opc::ACCESS_CHAIN,
                            words: vec![ptr_ty, res, ptr_id, idx_val.id],
                        });
                        if is_nonuniform {
                            self.decorate(res, dec::NON_UNIFORM, &[]);
                        }
                        Ok(LVal::Ptr {
                            ptr_id: res,
                            elem_ty: out_ty,
                            storage_class,
                            nonuniform: is_nonuniform,
                        })
                    }
                    LVal::Swizzle { .. } => Err("cannot index into a swizzle lvalue".into()),
                }
            }
            _ => Err("expression is not assignable".into()),
        }
    }

    fn load_lval(&mut self, fb: &mut FuncBuild, lv: &LVal) -> Result<Val, String> {
        match lv {
            LVal::Ptr { ptr_id, elem_ty, nonuniform, .. } => {
                let ty_id = self.spv_type(elem_ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst { opcode: opc::LOAD, words: vec![ty_id, res, *ptr_id] });
                if *nonuniform {
                    self.decorate(res, dec::NON_UNIFORM, &[]);
                }
                Ok(Val { id: res, ty: elem_ty.clone(), nonuniform: *nonuniform, const_val: None })
            }
            LVal::Swizzle { base_ptr, base_ty, indices } => {
                let base_ty_id = self.spv_type(base_ty)?;
                let loaded = self.alloc_id();
                fb.body
                    .push(Inst { opcode: opc::LOAD, words: vec![base_ty_id, loaded, *base_ptr] });
                let base_val =
                    Val { id: loaded, ty: base_ty.clone(), nonuniform: false, const_val: None };
                self.apply_swizzle(fb, base_val, indices)
            }
        }
    }

    fn store_lval(&mut self, fb: &mut FuncBuild, lv: &LVal, rhs: Val) -> Result<(), String> {
        match lv {
            LVal::Ptr { ptr_id, elem_ty, .. } => {
                let rhs = self.implicit_convert(fb, rhs, elem_ty)?;
                fb.body.push(Inst { opcode: opc::STORE, words: vec![*ptr_id, rhs.id] });
                Ok(())
            }
            LVal::Swizzle { base_ptr, base_ty, indices } => {
                let (sc_ty, base_len) = match base_ty {
                    Ty::Vec(s, n) => (*s, *n),
                    _ => return Err("swizzle write on non-vector".into()),
                };
                let target_ty = if indices.len() == 1 {
                    Ty::Scalar(sc_ty)
                } else {
                    Ty::Vec(sc_ty, indices.len() as u8)
                };
                let rhs = self.implicit_convert(fb, rhs, &target_ty)?;
                let base_ty_id = self.spv_type(base_ty)?;
                let old_id = self.alloc_id();
                fb.body
                    .push(Inst { opcode: opc::LOAD, words: vec![base_ty_id, old_id, *base_ptr] });

                // Build updated vector via OpVectorShuffle(old, rhs_vec, mapping...)
                let rhs_vec_id = if indices.len() == 1 {
                    let s_id = rhs.id;
                    let v2_id = self.spv_type(&Ty::Vec(sc_ty, 2))?;
                    let c = self.alloc_id();
                    fb.body.push(Inst {
                        opcode: opc::COMPOSITE_CONSTRUCT,
                        words: vec![v2_id, c, s_id, s_id],
                    });
                    c
                } else {
                    rhs.id
                };
                let mut shuffle = vec![0u32; usize::from(base_len)];
                for (i, slot) in shuffle.iter_mut().enumerate() {
                    *slot = i as u32;
                }
                for (src_pos, &dst_comp) in indices.iter().enumerate() {
                    shuffle[dst_comp as usize] = u32::from(base_len) + src_pos as u32;
                }
                let updated = self.alloc_id();
                let mut words = vec![base_ty_id, updated, old_id, rhs_vec_id];
                words.extend_from_slice(&shuffle);
                fb.body.push(Inst { opcode: opc::VECTOR_SHUFFLE, words });
                fb.body.push(Inst { opcode: opc::STORE, words: vec![*base_ptr, updated] });
                Ok(())
            }
        }
    }

    // ---- Expression emission ----

    fn emit_expr(&mut self, fb: &mut FuncBuild, expr: &Expr) -> Result<Val, String> {
        match expr {
            Expr::Bool(b) => Ok(Val {
                id: self.const_bool(*b)?,
                ty: Ty::Scalar(ScalarTy::Bool),
                nonuniform: false,
                const_val: Some(ConstVal::Bool(*b)),
            }),
            Expr::Int(v) => Ok(Val {
                id: self.const_int(*v)?,
                ty: Ty::Scalar(ScalarTy::Int),
                nonuniform: false,
                const_val: Some(ConstVal::Int(*v)),
            }),
            Expr::Uint(v) => Ok(Val {
                id: self.const_uint(*v)?,
                ty: Ty::Scalar(ScalarTy::Uint),
                nonuniform: false,
                const_val: Some(ConstVal::Uint(*v)),
            }),
            Expr::Float(v) => Ok(Val {
                id: self.const_float(*v)?,
                ty: Ty::Scalar(ScalarTy::Float),
                nonuniform: false,
                const_val: Some(ConstVal::Float(*v)),
            }),
            Expr::Ident(name) => {
                // Check local constants first
                for scope in fb.scopes.iter().rev() {
                    if let Some(binding) = scope.get(name) {
                        return match binding {
                            VarBinding::Const(v) => Ok(v.clone()),
                            VarBinding::Local { ptr_id, ty } => {
                                let lv = LVal::Ptr {
                                    ptr_id: *ptr_id,
                                    elem_ty: ty.clone(),
                                    storage_class: sc::FUNCTION,
                                    nonuniform: false,
                                };
                                self.load_lval(fb, &lv)
                            }
                        };
                    }
                }
                if let Some(cv) = self.const_globals.get(name).cloned() {
                    return Ok(cv);
                }
                let lv = self.emit_lval(fb, expr)?;
                self.load_lval(fb, &lv)
            }
            Expr::Field(base, field) => {
                // If base is a struct lvalue, access-chain directly to avoid loading the whole block/struct!
                if let Ok(lv) = self.try_lval_field(fb, base, field) {
                    return self.load_lval(fb, &lv);
                }
                let bval = self.emit_expr(fb, base)?;
                match &bval.ty {
                    Ty::Vec(_, n) => {
                        let swz = parse_swizzle(field, *n)?;
                        self.apply_swizzle(fb, bval, &swz)
                    }
                    Ty::Struct(sname) => {
                        let info = self
                            .structs
                            .get(sname)
                            .cloned()
                            .ok_or_else(|| format!("unknown struct '{sname}'"))?;
                        let (idx, (_, fty)) = info
                            .fields
                            .iter()
                            .enumerate()
                            .find(|(_, (fnm, _))| fnm == field)
                            .ok_or_else(|| format!("no field '{field}' on struct '{sname}'"))?;
                        let fty_id = self.spv_type(fty)?;
                        let res = self.alloc_id();
                        fb.body.push(Inst {
                            opcode: opc::COMPOSITE_EXTRACT,
                            words: vec![fty_id, res, bval.id, idx as u32],
                        });
                        Ok(Val {
                            id: res,
                            ty: fty.clone(),
                            nonuniform: bval.nonuniform,
                            const_val: None,
                        })
                    }
                    _ => Err(format!("cannot access '.{field}' on {:?}", bval.ty)),
                }
            }
            Expr::Index(base, idx_expr) => {
                // Prefer pointer access-chain if base is an lvalue (required for UBO/SSBO/descriptors/arrays!).
                if self.is_lvalue_expr(fb, base) {
                    let lv = self.emit_lval(fb, expr)?;
                    return self.load_lval(fb, &lv);
                }
                let bval = self.emit_expr(fb, base)?;
                let ival = self.emit_expr(fb, idx_expr)?;
                match &bval.ty {
                    Ty::Vec(s, _) => {
                        let out_ty = Ty::Scalar(*s);
                        let out_id = self.spv_type(&out_ty)?;
                        let res = self.alloc_id();
                        if let Some(ConstVal::Int(ci)) = ival.const_val {
                            fb.body.push(Inst {
                                opcode: opc::COMPOSITE_EXTRACT,
                                words: vec![out_id, res, bval.id, ci as u32],
                            });
                        } else if let Some(ConstVal::Uint(cu)) = ival.const_val {
                            fb.body.push(Inst {
                                opcode: opc::COMPOSITE_EXTRACT,
                                words: vec![out_id, res, bval.id, cu],
                            });
                        } else {
                            fb.body.push(Inst {
                                opcode: opc::VECTOR_EXTRACT_DYNAMIC,
                                words: vec![out_id, res, bval.id, ival.id],
                            });
                        }
                        Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
                    }
                    Ty::Mat(_, rows) => {
                        let col_ty = Ty::Vec(ScalarTy::Float, *rows);
                        if let Some(ConstVal::Int(ci)) = ival.const_val {
                            let col_ty_id = self.spv_type(&col_ty)?;
                            let res = self.alloc_id();
                            fb.body.push(Inst {
                                opcode: opc::COMPOSITE_EXTRACT,
                                words: vec![col_ty_id, res, bval.id, ci as u32],
                            });
                            Ok(Val { id: res, ty: col_ty, nonuniform: false, const_val: None })
                        } else {
                            // Spill rvalue matrix to a temp local to dynamically index its column.
                            let tmp = self.alloc_local(fb, &bval.ty)?;
                            fb.body.push(Inst { opcode: opc::STORE, words: vec![tmp, bval.id] });
                            let ptr_ty = self.spv_ptr_type(sc::FUNCTION, &col_ty)?;
                            let p = self.alloc_id();
                            fb.body.push(Inst {
                                opcode: opc::ACCESS_CHAIN,
                                words: vec![ptr_ty, p, tmp, ival.id],
                            });
                            let col_ty_id = self.spv_type(&col_ty)?;
                            let res = self.alloc_id();
                            fb.body
                                .push(Inst { opcode: opc::LOAD, words: vec![col_ty_id, res, p] });
                            Ok(Val { id: res, ty: col_ty, nonuniform: false, const_val: None })
                        }
                    }
                    Ty::Array { elem, .. } => {
                        let tmp = self.alloc_local(fb, &bval.ty)?;
                        fb.body.push(Inst { opcode: opc::STORE, words: vec![tmp, bval.id] });
                        let ptr_ty = self.spv_ptr_type(sc::FUNCTION, elem)?;
                        let p = self.alloc_id();
                        fb.body.push(Inst {
                            opcode: opc::ACCESS_CHAIN,
                            words: vec![ptr_ty, p, tmp, ival.id],
                        });
                        let ety_id = self.spv_type(elem)?;
                        let res = self.alloc_id();
                        fb.body.push(Inst { opcode: opc::LOAD, words: vec![ety_id, res, p] });
                        Ok(Val {
                            id: res,
                            ty: (**elem).clone(),
                            nonuniform: false,
                            const_val: None,
                        })
                    }
                    _ => Err(format!("cannot index into rvalue {:?}", bval.ty)),
                }
            }
            Expr::Unary(op, inner) => self.emit_unary(fb, *op, inner),
            Expr::PostInc(inner) => self.emit_inc_dec(fb, inner, true, false),
            Expr::PostDec(inner) => self.emit_inc_dec(fb, inner, false, false),
            Expr::Binary(op, a, b) => self.emit_binary(fb, *op, a, b),
            Expr::Ternary(cond, a, b) => self.emit_ternary(fb, cond, a, b),
            Expr::Assign(op, lhs, rhs) => self.emit_assign(fb, *op, lhs, rhs),
            Expr::Call(name, args) => self.emit_call(fb, name, args),
            Expr::ArrayCtor { elem_ty, len, args } => {
                let base = self.resolve_base_type(elem_ty, LayoutRule::None)?;
                let n = match len {
                    Some(le) => self.eval_const_int(le)? as u32,
                    None => args.len() as u32,
                };
                let arr_ty = Ty::Array { elem: Box::new(base.clone()), len: n, stride: None };
                let arr_ty_id = self.spv_type(&arr_ty)?;
                let mut vals = Vec::with_capacity(args.len());
                let mut all_const = true;
                for a in args {
                    let v = self.emit_expr(fb, a)?;
                    let v = self.implicit_convert(fb, v, &base)?;
                    if v.const_val.is_none() {
                        all_const = false;
                    }
                    vals.push(v.id);
                }
                let id = if all_const {
                    self.const_composite(arr_ty_id, vals)
                } else {
                    let res = self.alloc_id();
                    let mut words = vec![arr_ty_id, res];
                    words.extend_from_slice(&vals);
                    fb.body.push(Inst { opcode: opc::COMPOSITE_CONSTRUCT, words });
                    res
                };
                Ok(Val { id, ty: arr_ty, nonuniform: false, const_val: None })
            }
        }
    }

    fn is_lvalue_expr(&self, fb: &FuncBuild, expr: &Expr) -> bool {
        match expr {
            Expr::Ident(name) => {
                for scope in fb.scopes.iter().rev() {
                    if let Some(binding) = scope.get(name) {
                        return matches!(binding, VarBinding::Local { .. });
                    }
                }
                !self.const_globals.contains_key(name)
            }
            Expr::Field(b, _) | Expr::Index(b, _) => self.is_lvalue_expr(fb, b),
            _ => false,
        }
    }

    fn try_lval_field(
        &mut self,
        fb: &mut FuncBuild,
        base: &Expr,
        field: &str,
    ) -> Result<LVal, String> {
        // Only use access-chain fast path when base is an lvalue and NOT a vector swizzle.
        if !self.is_lvalue_expr(fb, base) {
            return Err("not lvalue".into());
        }
        let blv = self.emit_lval(fb, base)?;
        match blv {
            LVal::Ptr { ptr_id, elem_ty: Ty::Struct(sname), storage_class, nonuniform } => {
                let info = self
                    .structs
                    .get(&sname)
                    .cloned()
                    .ok_or_else(|| format!("unknown struct '{sname}'"))?;
                let (idx, (_, fty)) = info
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, (fnm, _))| fnm == field)
                    .ok_or_else(|| format!("no field '{field}' on struct '{sname}'"))?;
                let idx_id = self.const_int(idx as i32)?;
                let ptr_ty = self.spv_ptr_type(storage_class, fty)?;
                let res = self.alloc_id();
                fb.body.push(Inst {
                    opcode: opc::ACCESS_CHAIN,
                    words: vec![ptr_ty, res, ptr_id, idx_id],
                });
                if nonuniform {
                    self.decorate(res, dec::NON_UNIFORM, &[]);
                }
                Ok(LVal::Ptr { ptr_id: res, elem_ty: fty.clone(), storage_class, nonuniform })
            }
            _ => Err("not struct lvalue".into()),
        }
    }

    fn apply_swizzle(&mut self, fb: &mut FuncBuild, v: Val, swz: &[u32]) -> Result<Val, String> {
        let sc_ty = match v.ty {
            Ty::Vec(s, _) => s,
            _ => return Err("swizzle on non-vector".into()),
        };
        if swz.len() == 1 {
            let out_ty = Ty::Scalar(sc_ty);
            let out_id = self.spv_type(&out_ty)?;
            let res = self.alloc_id();
            fb.body.push(Inst {
                opcode: opc::COMPOSITE_EXTRACT,
                words: vec![out_id, res, v.id, swz[0]],
            });
            let cv = match v.const_val {
                Some(ConstVal::Vec(_, ref elems)) => elems.get(swz[0] as usize).cloned(),
                _ => None,
            };
            Ok(Val { id: res, ty: out_ty, nonuniform: v.nonuniform, const_val: cv })
        } else {
            let out_ty = Ty::Vec(sc_ty, swz.len() as u8);
            let out_id = self.spv_type(&out_ty)?;
            let res = self.alloc_id();
            let mut words = vec![out_id, res, v.id, v.id];
            words.extend_from_slice(swz);
            fb.body.push(Inst { opcode: opc::VECTOR_SHUFFLE, words });
            Ok(Val { id: res, ty: out_ty, nonuniform: v.nonuniform, const_val: None })
        }
    }

    fn emit_unary(&mut self, fb: &mut FuncBuild, op: UnaryOp, inner: &Expr) -> Result<Val, String> {
        match op {
            UnaryOp::PreInc => return self.emit_inc_dec(fb, inner, true, true),
            UnaryOp::PreDec => return self.emit_inc_dec(fb, inner, false, true),
            UnaryOp::Plus => return self.emit_expr(fb, inner),
            _ => {}
        }
        let v = self.emit_expr(fb, inner)?;
        match op {
            UnaryOp::Neg => {
                // Constant fold scalar negations (important for ivec2(-1, 1) ConstOffset!).
                match v.const_val {
                    Some(ConstVal::Int(i)) => {
                        let r = i.wrapping_neg();
                        return Ok(Val {
                            id: self.const_int(r)?,
                            ty: Ty::Scalar(ScalarTy::Int),
                            nonuniform: false,
                            const_val: Some(ConstVal::Int(r)),
                        });
                    }
                    Some(ConstVal::Float(f)) => {
                        let r = -f;
                        return Ok(Val {
                            id: self.const_float(r)?,
                            ty: Ty::Scalar(ScalarTy::Float),
                            nonuniform: false,
                            const_val: Some(ConstVal::Float(r)),
                        });
                    }
                    _ => {}
                }
                let ty_id = self.spv_type(&v.ty)?;
                let res = self.alloc_id();
                match v.ty.scalar_ty() {
                    Some(ScalarTy::Float) => {
                        self.emit_op(fb, opc::F_NEGATE, vec![ty_id, res, v.id], Some(res), true);
                    }
                    Some(ScalarTy::Int | ScalarTy::Uint) => {
                        fb.body.push(Inst { opcode: opc::S_NEGATE, words: vec![ty_id, res, v.id] });
                    }
                    _ => return Err(format!("cannot negate {:?}", v.ty)),
                }
                Ok(Val { id: res, ty: v.ty, nonuniform: v.nonuniform, const_val: None })
            }
            UnaryOp::Not => {
                let v = self.ensure_bool(fb, v)?;
                let ty_id = self.spv_type(&v.ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst { opcode: opc::LOGICAL_NOT, words: vec![ty_id, res, v.id] });
                Ok(Val { id: res, ty: v.ty, nonuniform: v.nonuniform, const_val: None })
            }
            UnaryOp::BitNot => {
                let ty_id = self.spv_type(&v.ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst { opcode: opc::NOT, words: vec![ty_id, res, v.id] });
                Ok(Val { id: res, ty: v.ty, nonuniform: v.nonuniform, const_val: None })
            }
            _ => unreachable!(),
        }
    }

    fn emit_inc_dec(
        &mut self,
        fb: &mut FuncBuild,
        inner: &Expr,
        is_inc: bool,
        is_pre: bool,
    ) -> Result<Val, String> {
        let lv = self.emit_lval(fb, inner)?;
        let old = self.load_lval(fb, &lv)?;
        let one = match old.ty.scalar_ty() {
            Some(ScalarTy::Int) => Val {
                id: self.const_int(1)?,
                ty: Ty::Scalar(ScalarTy::Int),
                nonuniform: false,
                const_val: Some(ConstVal::Int(1)),
            },
            Some(ScalarTy::Uint) => Val {
                id: self.const_uint(1)?,
                ty: Ty::Scalar(ScalarTy::Uint),
                nonuniform: false,
                const_val: Some(ConstVal::Uint(1)),
            },
            Some(ScalarTy::Float) => Val {
                id: self.const_float(1.0)?,
                ty: Ty::Scalar(ScalarTy::Float),
                nonuniform: false,
                const_val: Some(ConstVal::Float(1.0)),
            },
            _ => return Err("cannot increment/decrement non-numeric type".into()),
        };
        let op = if is_inc { BinOp::Add } else { BinOp::Sub };
        let new_val = self.emit_binary_vals(fb, op, old.clone(), one)?;
        self.store_lval(fb, &lv, new_val.clone())?;
        Ok(if is_pre { new_val } else { old })
    }

    fn emit_assign(
        &mut self,
        fb: &mut FuncBuild,
        op: AssignOp,
        lhs: &Expr,
        rhs: &Expr,
    ) -> Result<Val, String> {
        let lv = self.emit_lval(fb, lhs)?;
        let rval = self.emit_expr(fb, rhs)?;
        if op == AssignOp::Assign {
            let target_ty = match &lv {
                LVal::Ptr { elem_ty, .. } => elem_ty.clone(),
                LVal::Swizzle { base_ty, indices, .. } => {
                    let s = base_ty.scalar_ty().unwrap();
                    if indices.len() == 1 { Ty::Scalar(s) } else { Ty::Vec(s, indices.len() as u8) }
                }
            };
            let converted = self.implicit_convert(fb, rval, &target_ty)?;
            self.store_lval(fb, &lv, converted.clone())?;
            return Ok(converted);
        }
        let lval = self.load_lval(fb, &lv)?;
        let binop = match op {
            AssignOp::Add => BinOp::Add,
            AssignOp::Sub => BinOp::Sub,
            AssignOp::Mul => BinOp::Mul,
            AssignOp::Div => BinOp::Div,
            AssignOp::Mod => BinOp::Mod,
            AssignOp::Shl => BinOp::Shl,
            AssignOp::Shr => BinOp::Shr,
            AssignOp::BitAnd => BinOp::BitAnd,
            AssignOp::BitXor => BinOp::BitXor,
            AssignOp::BitOr => BinOp::BitOr,
            AssignOp::Assign => unreachable!(),
        };
        let res = self.emit_binary_vals(fb, binop, lval, rval)?;
        self.store_lval(fb, &lv, res.clone())?;
        Ok(res)
    }

    fn emit_binary(
        &mut self,
        fb: &mut FuncBuild,
        op: BinOp,
        a: &Expr,
        b: &Expr,
    ) -> Result<Val, String> {
        if op == BinOp::Comma {
            let _ = self.emit_expr(fb, a)?;
            return self.emit_expr(fb, b);
        }
        // Short-circuit && and ||
        if op == BinOp::LogAnd || op == BinOp::LogOr {
            let av = self.emit_expr(fb, a)?;
            let av = self.ensure_bool(fb, av)?;
            let start_end_bb = fb.cur_block;
            let rhs_bb = self.alloc_id();
            let merge_bb = self.alloc_id();
            let short_const =
                if op == BinOp::LogAnd { self.const_bool(false)? } else { self.const_bool(true)? };
            fb.body.push(Inst { opcode: opc::SELECTION_MERGE, words: vec![merge_bb, 0] });
            if op == BinOp::LogAnd {
                fb.body.push(Inst {
                    opcode: opc::BRANCH_CONDITIONAL,
                    words: vec![av.id, rhs_bb, merge_bb],
                });
            } else {
                fb.body.push(Inst {
                    opcode: opc::BRANCH_CONDITIONAL,
                    words: vec![av.id, merge_bb, rhs_bb],
                });
            }
            self.start_block(fb, rhs_bb);
            let bv = self.emit_expr(fb, b)?;
            let bv = self.ensure_bool(fb, bv)?;
            let rhs_end_bb = fb.cur_block;
            fb.body.push(Inst { opcode: opc::BRANCH, words: vec![merge_bb] });

            self.start_block(fb, merge_bb);
            let bool_ty = self.spv_type(&Ty::Scalar(ScalarTy::Bool))?;
            let res = self.alloc_id();
            fb.body.push(Inst {
                opcode: opc::PHI,
                words: vec![bool_ty, res, short_const, start_end_bb, bv.id, rhs_end_bb],
            });
            return Ok(Val {
                id: res,
                ty: Ty::Scalar(ScalarTy::Bool),
                nonuniform: false,
                const_val: None,
            });
        }
        let av = self.emit_expr(fb, a)?;
        let bv = self.emit_expr(fb, b)?;
        self.emit_binary_vals(fb, op, av, bv)
    }

    fn emit_ternary(
        &mut self,
        fb: &mut FuncBuild,
        cond: &Expr,
        then_e: &Expr,
        else_e: &Expr,
    ) -> Result<Val, String> {
        let cv = self.emit_expr(fb, cond)?;
        let cv = self.ensure_bool(fb, cv)?;
        let then_bb = self.alloc_id();
        let else_bb = self.alloc_id();
        let merge_bb = self.alloc_id();

        fb.body.push(Inst { opcode: opc::SELECTION_MERGE, words: vec![merge_bb, 0] });
        fb.body
            .push(Inst { opcode: opc::BRANCH_CONDITIONAL, words: vec![cv.id, then_bb, else_bb] });

        self.start_block(fb, then_bb);
        let tv = self.emit_expr(fb, then_e)?;
        let then_end_bb = fb.cur_block;
        let then_inst_idx = fb.body.len();
        fb.body.push(Inst { opcode: opc::BRANCH, words: vec![merge_bb] });

        self.start_block(fb, else_bb);
        let ev = self.emit_expr(fb, else_e)?;
        let else_end_bb = fb.cur_block;
        let else_inst_idx = fb.body.len();
        fb.body.push(Inst { opcode: opc::BRANCH, words: vec![merge_bb] });

        // Handle implicit numeric promotion between ternary branches if needed.
        let (final_ty, tv_id, ev_id) = if tv.ty == ev.ty {
            (tv.ty.clone(), tv.id, ev.id)
        } else {
            let common = common_arith_ty(&tv.ty, &ev.ty)?;
            // Insert conversion instructions right before the respective branch if needed.
            let mut shift = 0usize;
            let tv_id = if tv.ty != common {
                let mut tmp_insts = Vec::new();
                let cid = self.convert_or_splat_insts(&tv, &common, &mut tmp_insts)?;
                shift = tmp_insts.len();
                fb.body.splice(then_inst_idx..then_inst_idx, tmp_insts);
                cid
            } else {
                tv.id
            };
            let ev_id = if ev.ty != common {
                let mut tmp_insts = Vec::new();
                let cid = self.convert_or_splat_insts(&ev, &common, &mut tmp_insts)?;
                let idx = else_inst_idx + shift;
                fb.body.splice(idx..idx, tmp_insts);
                cid
            } else {
                ev.id
            };
            (common, tv_id, ev_id)
        };

        self.start_block(fb, merge_bb);
        let ty_id = self.spv_type(&final_ty)?;
        let res = self.alloc_id();
        fb.body.push(Inst {
            opcode: opc::PHI,
            words: vec![ty_id, res, tv_id, then_end_bb, ev_id, else_end_bb],
        });
        Ok(Val {
            id: res,
            ty: final_ty,
            nonuniform: tv.nonuniform || ev.nonuniform,
            const_val: None,
        })
    }

    fn emit_binary_vals(
        &mut self,
        fb: &mut FuncBuild,
        op: BinOp,
        mut a: Val,
        mut b: Val,
    ) -> Result<Val, String> {
        let nu = a.nonuniform || b.nonuniform;

        // Logical XOR
        if op == BinOp::LogXor {
            a = self.ensure_bool(fb, a)?;
            b = self.ensure_bool(fb, b)?;
            let ty_id = self.spv_type(&Ty::Scalar(ScalarTy::Bool))?;
            let res = self.alloc_id();
            fb.body
                .push(Inst { opcode: opc::LOGICAL_NOT_EQUAL, words: vec![ty_id, res, a.id, b.id] });
            return Ok(Val {
                id: res,
                ty: Ty::Scalar(ScalarTy::Bool),
                nonuniform: nu,
                const_val: None,
            });
        }

        // Matrix multiplication & matrix-scalar operations
        if matches!(a.ty, Ty::Mat(_, _)) || matches!(b.ty, Ty::Mat(_, _)) {
            return self.emit_matrix_binary(fb, op, a, b);
        }

        // Shifts: LHS determines result type; RHS can be int or uint (splat if LHS is vector and RHS is scalar).
        if matches!(op, BinOp::Shl | BinOp::Shr) {
            let lhs_sc = a.ty.scalar_ty().ok_or("shift requires integer operand")?;
            if !matches!(lhs_sc, ScalarTy::Int | ScalarTy::Uint) {
                return Err("shift requires integer operand".into());
            }
            if let Ty::Vec(_, n) = a.ty
                && b.ty.is_scalar()
            {
                b = self.splat_val(fb, b, n)?;
            }
            let ty_id = self.spv_type(&a.ty)?;
            let res = self.alloc_id();
            let opcode = match (op, lhs_sc) {
                (BinOp::Shl, _) => opc::SHIFT_LEFT_LOGICAL,
                (BinOp::Shr, ScalarTy::Uint) => opc::SHIFT_RIGHT_LOGICAL,
                (BinOp::Shr, ScalarTy::Int) => opc::SHIFT_RIGHT_ARITHMETIC,
                _ => unreachable!(),
            };
            fb.body.push(Inst { opcode, words: vec![ty_id, res, a.id, b.id] });
            if nu {
                self.decorate(res, dec::NON_UNIFORM, &[]);
            }
            return Ok(Val { id: res, ty: a.ty, nonuniform: nu, const_val: None });
        }

        // Vector * scalar / scalar * vector fast path for floats (`OpVectorTimesScalar`)
        if op == BinOp::Mul {
            if let (Ty::Vec(ScalarTy::Float, _), Ty::Scalar(_)) = (&a.ty, &b.ty) {
                let bs = self.implicit_convert(fb, b, &Ty::Scalar(ScalarTy::Float))?;
                let ty_id = self.spv_type(&a.ty)?;
                let res = self.alloc_id();
                self.emit_op(
                    fb,
                    opc::VECTOR_TIMES_SCALAR,
                    vec![ty_id, res, a.id, bs.id],
                    Some(res),
                    true,
                );
                return Ok(Val { id: res, ty: a.ty, nonuniform: nu, const_val: None });
            }
            if let (Ty::Scalar(_), Ty::Vec(ScalarTy::Float, _)) = (&a.ty, &b.ty) {
                let as_ = self.implicit_convert(fb, a, &Ty::Scalar(ScalarTy::Float))?;
                let ty_id = self.spv_type(&b.ty)?;
                let res = self.alloc_id();
                self.emit_op(
                    fb,
                    opc::VECTOR_TIMES_SCALAR,
                    vec![ty_id, res, b.id, as_.id],
                    Some(res),
                    true,
                );
                return Ok(Val { id: res, ty: b.ty, nonuniform: nu, const_val: None });
            }
        }

        // Align scalar types & vector shapes.
        let (a_aligned, b_aligned) = self.align_operands(fb, a, b)?;
        let common_ty = a_aligned.ty.clone();
        let sc_ty = common_ty
            .scalar_ty()
            .ok_or_else(|| format!("invalid binary operands {common_ty:?}"))?;

        // Equality / inequality on vectors returns scalar bool in GLSL!
        if matches!(op, BinOp::Eq | BinOp::Ne) && common_ty.is_vec() {
            let cmp = self.emit_componentwise_cmp(fb, op, a_aligned, b_aligned)?;
            let bool_ty_id = self.spv_type(&Ty::Scalar(ScalarTy::Bool))?;
            let res = self.alloc_id();
            let reduce_op = if op == BinOp::Eq { opc::ALL } else { opc::ANY };
            fb.body.push(Inst { opcode: reduce_op, words: vec![bool_ty_id, res, cmp.id] });
            return Ok(Val {
                id: res,
                ty: Ty::Scalar(ScalarTy::Bool),
                nonuniform: nu,
                const_val: None,
            });
        }

        // Scalar comparisons
        if matches!(op, BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge) {
            return self.emit_componentwise_cmp(fb, op, a_aligned, b_aligned);
        }

        // Arithmetic & bitwise
        let ty_id = self.spv_type(&common_ty)?;
        let res = self.alloc_id();
        let (opcode, is_fp) = match (op, sc_ty) {
            (BinOp::Add, ScalarTy::Float) => (opc::F_ADD, true),
            (BinOp::Add, ScalarTy::Int | ScalarTy::Uint) => (opc::I_ADD, false),
            (BinOp::Sub, ScalarTy::Float) => (opc::F_SUB, true),
            (BinOp::Sub, ScalarTy::Int | ScalarTy::Uint) => (opc::I_SUB, false),
            (BinOp::Mul, ScalarTy::Float) => (opc::F_MUL, true),
            (BinOp::Mul, ScalarTy::Int | ScalarTy::Uint) => (opc::I_MUL, false),
            (BinOp::Div, ScalarTy::Float) => (opc::F_DIV, true),
            (BinOp::Div, ScalarTy::Int) => (opc::S_DIV, false),
            (BinOp::Div, ScalarTy::Uint) => (opc::U_DIV, false),
            (BinOp::Mod, ScalarTy::Float) => (opc::F_MOD, true),
            (BinOp::Mod, ScalarTy::Int) => (opc::S_REM, false),
            (BinOp::Mod, ScalarTy::Uint) => (opc::U_MOD, false),
            (BinOp::BitAnd, ScalarTy::Int | ScalarTy::Uint) => (opc::BITWISE_AND, false),
            (BinOp::BitOr, ScalarTy::Int | ScalarTy::Uint) => (opc::BITWISE_OR, false),
            (BinOp::BitXor, ScalarTy::Int | ScalarTy::Uint) => (opc::BITWISE_XOR, false),
            _ => return Err(format!("unsupported binary op {op:?} on {common_ty:?}")),
        };
        self.emit_op(fb, opcode, vec![ty_id, res, a_aligned.id, b_aligned.id], Some(res), is_fp);
        if nu {
            self.decorate(res, dec::NON_UNIFORM, &[]);
        }
        Ok(Val { id: res, ty: common_ty, nonuniform: nu, const_val: None })
    }

    fn emit_componentwise_cmp(
        &mut self,
        fb: &mut FuncBuild,
        op: BinOp,
        a: Val,
        b: Val,
    ) -> Result<Val, String> {
        let sc_ty = a.ty.scalar_ty().ok_or("comparison requires scalar or vector")?;
        let out_ty = a.ty.with_scalar(ScalarTy::Bool);
        let out_ty_id = self.spv_type(&out_ty)?;
        let res = self.alloc_id();
        let opcode = match (op, sc_ty) {
            (BinOp::Eq, ScalarTy::Bool) => opc::LOGICAL_EQUAL,
            (BinOp::Ne, ScalarTy::Bool) => opc::LOGICAL_NOT_EQUAL,
            (BinOp::Eq, ScalarTy::Int | ScalarTy::Uint) => opc::I_EQUAL,
            (BinOp::Ne, ScalarTy::Int | ScalarTy::Uint) => opc::I_NOT_EQUAL,
            (BinOp::Lt, ScalarTy::Int) => opc::S_LESS_THAN,
            (BinOp::Le, ScalarTy::Int) => opc::S_LESS_THAN_EQUAL,
            (BinOp::Gt, ScalarTy::Int) => opc::S_GREATER_THAN,
            (BinOp::Ge, ScalarTy::Int) => opc::S_GREATER_THAN_EQUAL,
            (BinOp::Lt, ScalarTy::Uint) => opc::U_LESS_THAN,
            (BinOp::Le, ScalarTy::Uint) => opc::U_LESS_THAN_EQUAL,
            (BinOp::Gt, ScalarTy::Uint) => opc::U_GREATER_THAN,
            (BinOp::Ge, ScalarTy::Uint) => opc::U_GREATER_THAN_EQUAL,
            (BinOp::Eq, ScalarTy::Float) => opc::F_ORD_EQUAL,
            (BinOp::Ne, ScalarTy::Float) => opc::F_UNORD_NOT_EQUAL,
            (BinOp::Lt, ScalarTy::Float) => opc::F_ORD_LESS_THAN,
            (BinOp::Le, ScalarTy::Float) => opc::F_ORD_LESS_THAN_EQUAL,
            (BinOp::Gt, ScalarTy::Float) => opc::F_ORD_GREATER_THAN,
            (BinOp::Ge, ScalarTy::Float) => opc::F_ORD_GREATER_THAN_EQUAL,
            _ => return Err(format!("invalid comparison {op:?} on {sc_ty:?}")),
        };
        fb.body.push(Inst { opcode, words: vec![out_ty_id, res, a.id, b.id] });
        Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
    }

    fn emit_matrix_binary(
        &mut self,
        fb: &mut FuncBuild,
        op: BinOp,
        a: Val,
        b: Val,
    ) -> Result<Val, String> {
        if op == BinOp::Mul {
            match (&a.ty, &b.ty) {
                (Ty::Mat(c, r), Ty::Vec(ScalarTy::Float, n)) if c == n => {
                    let out_ty = Ty::Vec(ScalarTy::Float, *r);
                    let out_id = self.spv_type(&out_ty)?;
                    let res = self.alloc_id();
                    self.emit_op(
                        fb,
                        opc::MATRIX_TIMES_VECTOR,
                        vec![out_id, res, a.id, b.id],
                        Some(res),
                        true,
                    );
                    return Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None });
                }
                (Ty::Vec(ScalarTy::Float, n), Ty::Mat(c, r)) if r == n => {
                    let out_ty = Ty::Vec(ScalarTy::Float, *c);
                    let out_id = self.spv_type(&out_ty)?;
                    let res = self.alloc_id();
                    self.emit_op(
                        fb,
                        opc::VECTOR_TIMES_MATRIX,
                        vec![out_id, res, a.id, b.id],
                        Some(res),
                        true,
                    );
                    return Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None });
                }
                (Ty::Mat(c1, r1), Ty::Mat(c2, r2)) if c1 == r2 => {
                    let out_ty = Ty::Mat(*c2, *r1);
                    let out_id = self.spv_type(&out_ty)?;
                    let res = self.alloc_id();
                    self.emit_op(
                        fb,
                        opc::MATRIX_TIMES_MATRIX,
                        vec![out_id, res, a.id, b.id],
                        Some(res),
                        true,
                    );
                    return Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None });
                }
                (Ty::Mat(_, _), Ty::Scalar(_)) => {
                    let bs = self.implicit_convert(fb, b, &Ty::Scalar(ScalarTy::Float))?;
                    let out_id = self.spv_type(&a.ty)?;
                    let res = self.alloc_id();
                    self.emit_op(
                        fb,
                        opc::MATRIX_TIMES_SCALAR,
                        vec![out_id, res, a.id, bs.id],
                        Some(res),
                        true,
                    );
                    return Ok(Val { id: res, ty: a.ty, nonuniform: false, const_val: None });
                }
                (Ty::Scalar(_), Ty::Mat(_, _)) => {
                    let as_ = self.implicit_convert(fb, a, &Ty::Scalar(ScalarTy::Float))?;
                    let out_id = self.spv_type(&b.ty)?;
                    let res = self.alloc_id();
                    self.emit_op(
                        fb,
                        opc::MATRIX_TIMES_SCALAR,
                        vec![out_id, res, b.id, as_.id],
                        Some(res),
                        true,
                    );
                    return Ok(Val { id: res, ty: b.ty, nonuniform: false, const_val: None });
                }
                _ => {}
            }
        }
        Err(format!("unsupported matrix operation {op:?} on {:?} and {:?}", a.ty, b.ty))
    }

    // ---- Type conversions & splatting ----

    fn ensure_bool(&mut self, fb: &mut FuncBuild, v: Val) -> Result<Val, String> {
        if v.ty == Ty::Scalar(ScalarTy::Bool) {
            return Ok(v);
        }
        self.convert_val(fb, v, &Ty::Scalar(ScalarTy::Bool))
    }

    fn splat_val(&mut self, fb: &mut FuncBuild, v: Val, n: u8) -> Result<Val, String> {
        let sc = match v.ty {
            Ty::Scalar(s) => s,
            Ty::Vec(_, m) if m == n => return Ok(v),
            _ => return Err(format!("cannot splat {:?} to vec{n}", v.ty)),
        };
        let out_ty = Ty::Vec(sc, n);
        let out_id = self.spv_type(&out_ty)?;
        let res = self.alloc_id();
        let mut words = vec![out_id, res];
        for _ in 0..n {
            words.push(v.id);
        }
        fb.body.push(Inst { opcode: opc::COMPOSITE_CONSTRUCT, words });
        let cv = v.const_val.map(|c| ConstVal::Vec(sc, vec![c; usize::from(n)]));
        Ok(Val { id: res, ty: out_ty, nonuniform: v.nonuniform, const_val: cv })
    }

    fn align_operands(
        &mut self,
        fb: &mut FuncBuild,
        mut a: Val,
        mut b: Val,
    ) -> Result<(Val, Val), String> {
        let target_sc = match (a.ty.scalar_ty(), b.ty.scalar_ty()) {
            (Some(ScalarTy::Float), _) | (_, Some(ScalarTy::Float)) => ScalarTy::Float,
            (Some(ScalarTy::Uint), _) | (_, Some(ScalarTy::Uint)) => ScalarTy::Uint,
            (Some(ScalarTy::Int), _) | (_, Some(ScalarTy::Int)) => ScalarTy::Int,
            (Some(ScalarTy::Bool), Some(ScalarTy::Bool)) => ScalarTy::Bool,
            _ => {
                return Err(format!("incompatible binary operand types {:?} and {:?}", a.ty, b.ty));
            }
        };
        let target_len = a.ty.vec_len().unwrap_or(1).max(b.ty.vec_len().unwrap_or(1));
        let target_ty =
            if target_len == 1 { Ty::Scalar(target_sc) } else { Ty::Vec(target_sc, target_len) };

        if a.ty.scalar_ty() != Some(target_sc) {
            let a_conv_ty = a.ty.with_scalar(target_sc);
            a = self.convert_val(fb, a, &a_conv_ty)?;
        }
        if b.ty.scalar_ty() != Some(target_sc) {
            let b_conv_ty = b.ty.with_scalar(target_sc);
            b = self.convert_val(fb, b, &b_conv_ty)?;
        }
        if a.ty != target_ty && a.ty.is_scalar() {
            a = self.splat_val(fb, a, target_len)?;
        }
        if b.ty != target_ty && b.ty.is_scalar() {
            b = self.splat_val(fb, b, target_len)?;
        }
        if a.ty != b.ty {
            return Err(format!("mismatched operand shapes {:?} and {:?}", a.ty, b.ty));
        }
        Ok((a, b))
    }

    fn implicit_convert(&mut self, fb: &mut FuncBuild, v: Val, target: &Ty) -> Result<Val, String> {
        if &v.ty == target {
            return Ok(v);
        }
        if v.ty.is_scalar() && target.is_vec() {
            let sc = target.scalar_ty().unwrap();
            let s = self.convert_val(fb, v, &Ty::Scalar(sc))?;
            return self.splat_val(fb, s, target.vec_len().unwrap());
        }
        self.convert_val(fb, v, target)
    }

    fn convert_or_splat_insts(
        &mut self,
        v: &Val,
        target: &Ty,
        out: &mut Vec<Inst>,
    ) -> Result<u32, String> {
        if &v.ty == target {
            return Ok(v.id);
        }
        if v.ty.is_scalar()
            && let Ty::Vec(sc, n) = *target
        {
            let scalar_ty = Ty::Scalar(sc);
            let s_id = self.convert_scalar_or_vec_insts(v, &scalar_ty, out)?;
            let vec_ty_id = self.spv_type(target)?;
            let res = self.alloc_id();
            let mut words = vec![vec_ty_id, res];
            for _ in 0..n {
                words.push(s_id);
            }
            out.push(Inst { opcode: opc::COMPOSITE_CONSTRUCT, words });
            return Ok(res);
        }
        self.convert_scalar_or_vec_insts(v, target, out)
    }

    fn convert_scalar_or_vec_insts(
        &mut self,
        v: &Val,
        target: &Ty,
        out: &mut Vec<Inst>,
    ) -> Result<u32, String> {
        if &v.ty == target {
            return Ok(v.id);
        }
        let src_sc = v.ty.scalar_ty().ok_or("cannot convert non-numeric")?;
        let dst_sc = target.scalar_ty().ok_or("cannot convert to non-numeric")?;
        let dst_id = self.spv_type(target)?;
        let res = self.alloc_id();
        match (src_sc, dst_sc) {
            (ScalarTy::Int, ScalarTy::Float) => {
                out.push(Inst { opcode: opc::CONVERT_S_TO_F, words: vec![dst_id, res, v.id] });
            }
            (ScalarTy::Uint, ScalarTy::Float) => {
                out.push(Inst { opcode: opc::CONVERT_U_TO_F, words: vec![dst_id, res, v.id] });
            }
            (ScalarTy::Float, ScalarTy::Int) => {
                out.push(Inst { opcode: opc::CONVERT_F_TO_S, words: vec![dst_id, res, v.id] });
            }
            (ScalarTy::Float, ScalarTy::Uint) => {
                out.push(Inst { opcode: opc::CONVERT_F_TO_U, words: vec![dst_id, res, v.id] });
            }
            (ScalarTy::Int, ScalarTy::Uint) | (ScalarTy::Uint, ScalarTy::Int) => {
                out.push(Inst { opcode: opc::BITCAST, words: vec![dst_id, res, v.id] });
            }
            (ScalarTy::Bool, ScalarTy::Float) => {
                let one = self.const_splat_float(target, 1.0)?;
                let zero = self.const_splat_float(target, 0.0)?;
                out.push(Inst { opcode: opc::SELECT, words: vec![dst_id, res, v.id, one, zero] });
            }
            (ScalarTy::Bool, ScalarTy::Int) => {
                let one = self.const_splat_int(target, 1)?;
                let zero = self.const_splat_int(target, 0)?;
                out.push(Inst { opcode: opc::SELECT, words: vec![dst_id, res, v.id, one, zero] });
            }
            (ScalarTy::Bool, ScalarTy::Uint) => {
                let one = self.const_splat_uint(target, 1)?;
                let zero = self.const_splat_uint(target, 0)?;
                out.push(Inst { opcode: opc::SELECT, words: vec![dst_id, res, v.id, one, zero] });
            }
            (ScalarTy::Float, ScalarTy::Bool) => {
                let zero = self.const_splat_float(&v.ty, 0.0)?;
                out.push(Inst {
                    opcode: opc::F_UNORD_NOT_EQUAL,
                    words: vec![dst_id, res, v.id, zero],
                });
            }
            (ScalarTy::Int, ScalarTy::Bool) => {
                let zero = self.const_splat_int(&v.ty, 0)?;
                out.push(Inst { opcode: opc::I_NOT_EQUAL, words: vec![dst_id, res, v.id, zero] });
            }
            (ScalarTy::Uint, ScalarTy::Bool) => {
                let zero = self.const_splat_uint(&v.ty, 0)?;
                out.push(Inst { opcode: opc::I_NOT_EQUAL, words: vec![dst_id, res, v.id, zero] });
            }
            _ => return Err(format!("cannot convert {:?} to {:?}", v.ty, target)),
        }
        Ok(res)
    }

    fn convert_val(&mut self, fb: &mut FuncBuild, v: Val, target: &Ty) -> Result<Val, String> {
        if &v.ty == target {
            return Ok(v);
        }
        // Constant-fold scalar conversions where possible
        if let Ok(cv) = self.convert_const_val(v.clone(), target) {
            return Ok(cv);
        }
        let mut insts = Vec::new();
        let res = self.convert_scalar_or_vec_insts(&v, target, &mut insts)?;
        fb.body.extend(insts);
        if v.nonuniform {
            self.decorate(res, dec::NON_UNIFORM, &[]);
        }
        Ok(Val { id: res, ty: target.clone(), nonuniform: v.nonuniform, const_val: None })
    }

    fn const_splat_float(&mut self, ty: &Ty, v: f32) -> Result<u32, String> {
        let s = self.const_float(v)?;
        match ty {
            Ty::Scalar(_) => Ok(s),
            Ty::Vec(_, n) => {
                let tid = self.spv_type(ty)?;
                Ok(self.const_composite(tid, vec![s; usize::from(*n)]))
            }
            _ => Err("expected float scalar or vector".into()),
        }
    }

    fn const_splat_int(&mut self, ty: &Ty, v: i32) -> Result<u32, String> {
        let s = self.const_int(v)?;
        match ty {
            Ty::Scalar(_) => Ok(s),
            Ty::Vec(_, n) => {
                let tid = self.spv_type(ty)?;
                Ok(self.const_composite(tid, vec![s; usize::from(*n)]))
            }
            _ => Err("expected int scalar or vector".into()),
        }
    }

    fn const_splat_uint(&mut self, ty: &Ty, v: u32) -> Result<u32, String> {
        let s = self.const_uint(v)?;
        match ty {
            Ty::Scalar(_) => Ok(s),
            Ty::Vec(_, n) => {
                let tid = self.spv_type(ty)?;
                Ok(self.const_composite(tid, vec![s; usize::from(*n)]))
            }
            _ => Err("expected uint scalar or vector".into()),
        }
    }

    // ---- Function calls, constructors, & GLSL built-ins ----

    fn emit_call(&mut self, fb: &mut FuncBuild, name: &str, args: &[Expr]) -> Result<Val, String> {
        // nonuniformEXT(x)
        if name == "nonuniformEXT" {
            if args.len() != 1 {
                return Err("nonuniformEXT expects 1 argument".into());
            }
            let mut v = self.emit_expr(fb, &args[0])?;
            if v.const_val.is_none() {
                self.add_cap(cap::SHADER_NON_UNIFORM);
                self.decorate(v.id, dec::NON_UNIFORM, &[]);
                v.nonuniform = true;
            }
            return Ok(v);
        }

        // Combined image-sampler constructors: sampler2D(tex, smp), sampler3D(tex, smp), samplerCube(tex, smp), ...
        if let Some((st, dim)) = parse_sampler_ctor(name) {
            if args.len() != 2 {
                return Err(format!("{name} constructor expects 2 arguments"));
            }
            let img = self.emit_expr(fb, &args[0])?;
            let smp = self.emit_expr(fb, &args[1])?;
            let out_ty = Ty::SampledImage { sampled_ty: st, dim };
            let out_id = self.spv_type(&out_ty)?;
            let res = self.alloc_id();
            fb.body.push(Inst {
                opcode: opc::SAMPLED_IMAGE,
                words: vec![out_id, res, img.id, smp.id],
            });
            let nu = img.nonuniform || smp.nonuniform;
            if nu {
                self.decorate(res, dec::NON_UNIFORM, &[]);
            }
            return Ok(Val { id: res, ty: out_ty, nonuniform: nu, const_val: None });
        }

        // Built-in scalar/vector/matrix/struct type constructors
        if is_builtin_type_name(name) || self.structs.contains_key(name) {
            return self.emit_type_ctor(fb, name, args);
        }

        // User-defined function call (handles `in`, `out`, `inout` parameters + overloading)
        if let Some(sigs) = self.funcs.get(name).cloned() {
            return self.emit_user_call(fb, name, &sigs, args);
        }

        // Built-in functions
        self.emit_builtin_call(fb, name, args)
    }

    fn emit_type_ctor(
        &mut self,
        fb: &mut FuncBuild,
        name: &str,
        args: &[Expr],
    ) -> Result<Val, String> {
        let target_ty = self.resolve_base_type(name, LayoutRule::None)?;
        let mut vals = Vec::with_capacity(args.len());
        for a in args {
            vals.push(self.emit_expr(fb, a)?);
        }

        match &target_ty {
            Ty::Scalar(_) => {
                if vals.len() != 1 {
                    return Err(format!("scalar constructor '{name}' expects 1 argument"));
                }
                let v = vals.pop().unwrap();
                // If argument is a vector, extract component 0 first (GLSL allows `float(v4)`).
                let v = if let Ty::Vec(s, _) = v.ty {
                    let s_id = self.spv_type(&Ty::Scalar(s))?;
                    let ex = self.alloc_id();
                    fb.body.push(Inst {
                        opcode: opc::COMPOSITE_EXTRACT,
                        words: vec![s_id, ex, v.id, 0],
                    });
                    Val { id: ex, ty: Ty::Scalar(s), nonuniform: v.nonuniform, const_val: None }
                } else {
                    v
                };
                self.convert_val(fb, v, &target_ty)
            }
            Ty::Vec(sc_ty, n) => {
                // Single-argument fast paths
                if vals.len() == 1 {
                    let v = vals.pop().unwrap();
                    if v.ty.is_scalar() {
                        let sv = self.convert_val(fb, v, &Ty::Scalar(*sc_ty))?;
                        if let Some(ref c) = sv.const_val {
                            let cvec = ConstVal::Vec(*sc_ty, vec![c.clone(); usize::from(*n)]);
                            let id = self.const_val_to_id(&cvec)?;
                            return Ok(Val {
                                id,
                                ty: target_ty,
                                nonuniform: false,
                                const_val: Some(cvec),
                            });
                        }
                        return self.splat_val(fb, sv, *n);
                    }
                    if let Ty::Vec(src_sc, m) = v.ty {
                        if m == *n {
                            return self.convert_val(fb, v, &target_ty);
                        }
                        if m > *n {
                            // Truncate vector
                            let trunc_ty = Ty::Vec(src_sc, *n);
                            let trunc_id = self.spv_type(&trunc_ty)?;
                            let res = self.alloc_id();
                            let mut words = vec![trunc_id, res, v.id, v.id];
                            for i in 0..*n {
                                words.push(u32::from(i));
                            }
                            fb.body.push(Inst { opcode: opc::VECTOR_SHUFFLE, words });
                            let tv = Val {
                                id: res,
                                ty: trunc_ty,
                                nonuniform: v.nonuniform,
                                const_val: None,
                            };
                            return self.convert_val(fb, tv, &target_ty);
                        }
                    }
                }

                // General flattening constructor
                let mut scalar_ids = Vec::new();
                let mut const_elems = Vec::new();
                let mut all_const = true;
                for v in vals {
                    match v.ty {
                        Ty::Scalar(_) => {
                            let sv = self.convert_val(fb, v, &Ty::Scalar(*sc_ty))?;
                            if let Some(c) = sv.const_val {
                                const_elems.push(c);
                            } else {
                                all_const = false;
                            }
                            scalar_ids.push(sv.id);
                        }
                        Ty::Vec(s, m) => {
                            let converted = self.convert_val(fb, v, &Ty::Vec(*sc_ty, m))?;
                            let _ = s;
                            let elem_ty_id = self.spv_type(&Ty::Scalar(*sc_ty))?;
                            for i in 0..m {
                                if let Some(ConstVal::Vec(_, ref cvs)) = converted.const_val {
                                    let c = cvs[usize::from(i)].clone();
                                    let cid = self.const_val_to_id(&c)?;
                                    const_elems.push(c);
                                    scalar_ids.push(cid);
                                } else {
                                    all_const = false;
                                    let ex = self.alloc_id();
                                    fb.body.push(Inst {
                                        opcode: opc::COMPOSITE_EXTRACT,
                                        words: vec![elem_ty_id, ex, converted.id, u32::from(i)],
                                    });
                                    scalar_ids.push(ex);
                                }
                            }
                        }
                        _ => return Err(format!("invalid argument {:?} in {name}()", v.ty)),
                    }
                }
                if scalar_ids.len() < usize::from(*n) {
                    return Err(format!(
                        "too few components for '{name}': got {}, need {n}",
                        scalar_ids.len()
                    ));
                }
                scalar_ids.truncate(usize::from(*n));
                if all_const && const_elems.len() >= usize::from(*n) {
                    const_elems.truncate(usize::from(*n));
                    let cv = ConstVal::Vec(*sc_ty, const_elems);
                    let id = self.const_val_to_id(&cv)?;
                    return Ok(Val { id, ty: target_ty, nonuniform: false, const_val: Some(cv) });
                }
                let ty_id = self.spv_type(&target_ty)?;
                let res = self.alloc_id();
                let mut words = vec![ty_id, res];
                words.extend_from_slice(&scalar_ids);
                fb.body.push(Inst { opcode: opc::COMPOSITE_CONSTRUCT, words });
                Ok(Val { id: res, ty: target_ty, nonuniform: false, const_val: None })
            }
            Ty::Mat(cols, rows) => {
                let col_ty = Ty::Vec(ScalarTy::Float, *rows);
                let col_ty_id = self.spv_type(&col_ty)?;
                let f_ty_id = self.spv_type(&Ty::Scalar(ScalarTy::Float))?;
                let mat_ty_id = self.spv_type(&target_ty)?;

                // Single scalar -> diagonal matrix
                if vals.len() == 1 && vals[0].ty.is_scalar() {
                    let s =
                        self.convert_val(fb, vals.pop().unwrap(), &Ty::Scalar(ScalarTy::Float))?;
                    let zero = self.const_float(0.0)?;
                    let mut col_ids = Vec::with_capacity(usize::from(*cols));
                    for c in 0..*cols {
                        let mut elems = Vec::with_capacity(usize::from(*rows));
                        for r in 0..*rows {
                            elems.push(if c == r { s.id } else { zero });
                        }
                        let cid = self.alloc_id();
                        let mut w = vec![col_ty_id, cid];
                        w.extend_from_slice(&elems);
                        fb.body.push(Inst { opcode: opc::COMPOSITE_CONSTRUCT, words: w });
                        col_ids.push(cid);
                    }
                    let res = self.alloc_id();
                    let mut w = vec![mat_ty_id, res];
                    w.extend_from_slice(&col_ids);
                    fb.body.push(Inst { opcode: opc::COMPOSITE_CONSTRUCT, words: w });
                    return Ok(Val { id: res, ty: target_ty, nonuniform: false, const_val: None });
                }

                // Matrix -> matrix resize (e.g. mat3(mat4))
                if vals.len() == 1
                    && let Ty::Mat(sc, sr) = vals[0].ty
                {
                    let src = vals.pop().unwrap();
                    let src_col_id = self.spv_type(&Ty::Vec(ScalarTy::Float, sr))?;
                    let zero = self.const_float(0.0)?;
                    let one = self.const_float(1.0)?;
                    let mut col_ids = Vec::with_capacity(usize::from(*cols));
                    for c in 0..*cols {
                        let src_col = if c < sc {
                            let cid = self.alloc_id();
                            fb.body.push(Inst {
                                opcode: opc::COMPOSITE_EXTRACT,
                                words: vec![src_col_id, cid, src.id, u32::from(c)],
                            });
                            Some(cid)
                        } else {
                            None
                        };
                        let mut elems = Vec::with_capacity(usize::from(*rows));
                        for r in 0..*rows {
                            if let Some(sc_id) = src_col
                                && r < sr
                            {
                                let eid = self.alloc_id();
                                fb.body.push(Inst {
                                    opcode: opc::COMPOSITE_EXTRACT,
                                    words: vec![f_ty_id, eid, sc_id, u32::from(r)],
                                });
                                elems.push(eid);
                            } else {
                                elems.push(if c == r { one } else { zero });
                            }
                        }
                        let cid = self.alloc_id();
                        let mut w = vec![col_ty_id, cid];
                        w.extend_from_slice(&elems);
                        fb.body.push(Inst { opcode: opc::COMPOSITE_CONSTRUCT, words: w });
                        col_ids.push(cid);
                    }
                    let res = self.alloc_id();
                    let mut w = vec![mat_ty_id, res];
                    w.extend_from_slice(&col_ids);
                    fb.body.push(Inst { opcode: opc::COMPOSITE_CONSTRUCT, words: w });
                    return Ok(Val { id: res, ty: target_ty, nonuniform: false, const_val: None });
                }

                // Direct column-vector construction: mat4(v0, v1, v2, v3)
                if vals.len() == usize::from(*cols)
                    && vals.iter().all(|v| v.ty.vec_len() == Some(*rows))
                {
                    let mut col_ids = Vec::with_capacity(vals.len());
                    for v in vals {
                        let cv = self.convert_val(fb, v, &col_ty)?;
                        col_ids.push(cv.id);
                    }
                    let res = self.alloc_id();
                    let mut w = vec![mat_ty_id, res];
                    w.extend_from_slice(&col_ids);
                    fb.body.push(Inst { opcode: opc::COMPOSITE_CONSTRUCT, words: w });
                    return Ok(Val { id: res, ty: target_ty, nonuniform: false, const_val: None });
                }

                // Flatten scalars column-major
                let mut floats = Vec::new();
                for v in vals {
                    match v.ty {
                        Ty::Scalar(_) => {
                            let fv = self.convert_val(fb, v, &Ty::Scalar(ScalarTy::Float))?;
                            floats.push(fv.id);
                        }
                        Ty::Vec(_, m) => {
                            let fv = self.convert_val(fb, v, &Ty::Vec(ScalarTy::Float, m))?;
                            for i in 0..m {
                                let eid = self.alloc_id();
                                fb.body.push(Inst {
                                    opcode: opc::COMPOSITE_EXTRACT,
                                    words: vec![f_ty_id, eid, fv.id, u32::from(i)],
                                });
                                floats.push(eid);
                            }
                        }
                        _ => return Err(format!("invalid matrix constructor arg {:?}", v.ty)),
                    }
                }
                let need = usize::from(*cols) * usize::from(*rows);
                if floats.len() < need {
                    return Err(format!(
                        "too few floats for '{name}': got {}, need {need}",
                        floats.len()
                    ));
                }
                let mut col_ids = Vec::with_capacity(usize::from(*cols));
                for c in 0..usize::from(*cols) {
                    let cid = self.alloc_id();
                    let mut w = vec![col_ty_id, cid];
                    for r in 0..usize::from(*rows) {
                        w.push(floats[c * usize::from(*rows) + r]);
                    }
                    fb.body.push(Inst { opcode: opc::COMPOSITE_CONSTRUCT, words: w });
                    col_ids.push(cid);
                }
                let res = self.alloc_id();
                let mut w = vec![mat_ty_id, res];
                w.extend_from_slice(&col_ids);
                fb.body.push(Inst { opcode: opc::COMPOSITE_CONSTRUCT, words: w });
                Ok(Val { id: res, ty: target_ty, nonuniform: false, const_val: None })
            }
            Ty::Struct(sname) => {
                let info = self
                    .structs
                    .get(sname)
                    .cloned()
                    .ok_or_else(|| format!("unknown struct '{sname}'"))?;
                if vals.len() != info.fields.len() {
                    return Err(format!(
                        "struct '{sname}' constructor expects {} args, got {}",
                        info.fields.len(),
                        vals.len()
                    ));
                }
                let mut fids = Vec::with_capacity(vals.len());
                for (v, (_, ft)) in vals.into_iter().zip(&info.fields) {
                    let cv = self.implicit_convert(fb, v, ft)?;
                    fids.push(cv.id);
                }
                let st_id = self.spv_type(&target_ty)?;
                let res = self.alloc_id();
                let mut w = vec![st_id, res];
                w.extend_from_slice(&fids);
                fb.body.push(Inst { opcode: opc::COMPOSITE_CONSTRUCT, words: w });
                Ok(Val { id: res, ty: target_ty, nonuniform: false, const_val: None })
            }
            _ => Err(format!("cannot construct type '{name}'")),
        }
    }

    fn emit_user_call(
        &mut self,
        fb: &mut FuncBuild,
        name: &str,
        sigs: &[FuncSig],
        args: &[Expr],
    ) -> Result<Val, String> {
        // Pre-evaluate `in` arguments (or check lval types for `out`/`inout`) to pick overload.
        let matching: Vec<&FuncSig> =
            sigs.iter().filter(|s| s.params.len() == args.len()).collect();
        if matching.is_empty() {
            return Err(format!("no overload of '{name}' takes {} arguments", args.len()));
        }

        // If multiple overloads share this arity, evaluate `in` arguments once and reuse them.
        let mut pre_eval: Vec<Option<Val>> = vec![None; args.len()];
        let sig = if matching.len() == 1 {
            matching[0].clone()
        } else {
            let mut arg_tys = Vec::with_capacity(args.len());
            for (idx, a) in args.iter().enumerate() {
                let any_out = matching
                    .iter()
                    .any(|s| matches!(s.params[idx].0, StorageQual::Out | StorageQual::InOut));
                if any_out {
                    let lv = self.emit_lval(fb, a)?;
                    let ty = match lv {
                        LVal::Ptr { elem_ty, .. } => elem_ty,
                        LVal::Swizzle { base_ty, indices, .. } => {
                            let s = base_ty.scalar_ty().unwrap();
                            if indices.len() == 1 {
                                Ty::Scalar(s)
                            } else {
                                Ty::Vec(s, indices.len() as u8)
                            }
                        }
                    };
                    arg_tys.push(ty);
                } else {
                    let v = self.emit_expr(fb, a)?;
                    arg_tys.push(v.ty.clone());
                    pre_eval[idx] = Some(v);
                }
            }
            let exact = matching
                .iter()
                .find(|s| s.params.iter().zip(&arg_tys).all(|((_, pt), at)| pt == at));
            let chosen = exact.copied().unwrap_or(matching[0]);
            chosen.clone()
        };

        let mut call_arg_ids = Vec::with_capacity(args.len());
        let mut copy_back: Vec<(LVal, u32, Ty)> = Vec::new();

        for (idx, (arg_expr, (pq, pty))) in args.iter().zip(&sig.params).enumerate() {
            if matches!(pq, StorageQual::Out | StorageQual::InOut) {
                let lv = self.emit_lval(fb, arg_expr)?;
                let tmp_ptr = self.alloc_local(fb, pty)?;
                if *pq == StorageQual::InOut {
                    let cur = self.load_lval(fb, &lv)?;
                    let cur = self.implicit_convert(fb, cur, pty)?;
                    fb.body.push(Inst { opcode: opc::STORE, words: vec![tmp_ptr, cur.id] });
                }
                call_arg_ids.push(tmp_ptr);
                copy_back.push((lv, tmp_ptr, pty.clone()));
            } else {
                let v = match pre_eval[idx].take() {
                    Some(v) => v,
                    None => self.emit_expr(fb, arg_expr)?,
                };
                let v = self.implicit_convert(fb, v, pty)?;
                call_arg_ids.push(v.id);
            }
        }

        let ret_ty_id = self.spv_type(&sig.ret_ty)?;
        let res = self.alloc_id();
        let mut words = vec![ret_ty_id, res, sig.spv_id];
        words.extend_from_slice(&call_arg_ids);
        fb.body.push(Inst { opcode: opc::FUNCTION_CALL, words });

        for (lv, tmp_ptr, pty) in copy_back {
            let pty_id = self.spv_type(&pty)?;
            let loaded = self.alloc_id();
            fb.body.push(Inst { opcode: opc::LOAD, words: vec![pty_id, loaded, tmp_ptr] });
            let v = Val { id: loaded, ty: pty, nonuniform: false, const_val: None };
            self.store_lval(fb, &lv, v)?;
        }

        Ok(Val { id: res, ty: sig.ret_ty, nonuniform: false, const_val: None })
    }

    fn emit_ext_inst(
        &mut self,
        fb: &mut FuncBuild,
        ext_op: u32,
        ret_ty: Ty,
        operands: &[u32],
    ) -> Result<Val, String> {
        let ret_id = self.spv_type(&ret_ty)?;
        let res = self.alloc_id();
        let mut words = vec![ret_id, res, self.glsl_ext_id, ext_op];
        words.extend_from_slice(operands);
        fb.body.push(Inst { opcode: opc::EXT_INST, words });
        Ok(Val { id: res, ty: ret_ty, nonuniform: false, const_val: None })
    }

    fn extract_image_from_sampled(
        &mut self,
        fb: &mut FuncBuild,
        sampled: &Val,
    ) -> Result<(u32, Ty), String> {
        match sampled.ty {
            Ty::SampledImage { sampled_ty, dim } => {
                let img_ty = Ty::Image { sampled_ty, dim, sampled: 1, format: 0 };
                let img_ty_id = self.spv_type(&img_ty)?;
                let img_id = self.alloc_id();
                fb.body
                    .push(Inst { opcode: opc::IMAGE, words: vec![img_ty_id, img_id, sampled.id] });
                if sampled.nonuniform {
                    self.decorate(img_id, dec::NON_UNIFORM, &[]);
                }
                Ok((img_id, img_ty))
            }
            Ty::Image { .. } => Ok((sampled.id, sampled.ty.clone())),
            _ => Err(format!("expected sampler or image, got {:?}", sampled.ty)),
        }
    }

    fn emit_builtin_call(
        &mut self,
        fb: &mut FuncBuild,
        name: &str,
        args: &[Expr],
    ) -> Result<Val, String> {
        // For texture/image operations, evaluate coordinate/LOD/offset arguments
        // before the sampler argument so any OpSampledImage constructed in
        // args[0] is emitted in the same basic block as its consumer (required
        // by SPIR-V VUID-StandaloneSpirv-OpSampledImage).
        let is_tex_op = matches!(
            name,
            "texture"
                | "textureLod"
                | "textureLodOffset"
                | "textureProj"
                | "textureGrad"
                | "textureGather"
                | "texelFetch"
                | "textureSize"
                | "textureQueryLod"
                | "textureQueryLevels"
        );
        let mut vals = Vec::with_capacity(args.len());
        if is_tex_op && !args.is_empty() {
            let mut rest = Vec::with_capacity(args.len() - 1);
            for a in &args[1..] {
                rest.push(self.emit_expr(fb, a)?);
            }
            let first = self.emit_expr(fb, &args[0])?;
            vals.push(first);
            vals.extend(rest);
        } else {
            for a in args {
                vals.push(self.emit_expr(fb, a)?);
            }
        }

        match name {
            // ---- Single-arg float GLSL.std.450 ----
            "round" | "roundEven" | "trunc" | "floor" | "ceil" | "fract" | "radians"
            | "degrees" | "sin" | "cos" | "tan" | "asin" | "acos" | "sinh" | "cosh" | "tanh"
            | "asinh" | "acosh" | "atanh" | "exp" | "log" | "exp2" | "log2" | "sqrt"
            | "inversesqrt" | "normalize" => {
                if vals.len() != 1 {
                    return Err(format!("{name}() expects 1 argument"));
                }
                let a = vals.pop().unwrap();
                let target = a.ty.with_scalar(ScalarTy::Float);
                let a = self.convert_val(fb, a, &target)?;
                let op = match name {
                    "round" => glsl450::ROUND,
                    "roundEven" => glsl450::ROUND_EVEN,
                    "trunc" => glsl450::TRUNC,
                    "floor" => glsl450::FLOOR,
                    "ceil" => glsl450::CEIL,
                    "fract" => glsl450::FRACT,
                    "radians" => glsl450::RADIANS,
                    "degrees" => glsl450::DEGREES,
                    "sin" => glsl450::SIN,
                    "cos" => glsl450::COS,
                    "tan" => glsl450::TAN,
                    "asin" => glsl450::ASIN,
                    "acos" => glsl450::ACOS,
                    "sinh" => glsl450::SINH,
                    "cosh" => glsl450::COSH,
                    "tanh" => glsl450::TANH,
                    "asinh" => glsl450::ASINH,
                    "acosh" => glsl450::ACOSH,
                    "atanh" => glsl450::ATANH,
                    "exp" => glsl450::EXP,
                    "log" => glsl450::LOG,
                    "exp2" => glsl450::EXP2,
                    "log2" => glsl450::LOG2,
                    "sqrt" => glsl450::SQRT,
                    "inversesqrt" => glsl450::INVERSE_SQRT,
                    "normalize" => glsl450::NORMALIZE,
                    _ => unreachable!(),
                };
                self.emit_ext_inst(fb, op, a.ty, &[a.id])
            }
            "atan" => {
                if vals.len() == 1 {
                    let a = vals.pop().unwrap();
                    let target = a.ty.with_scalar(ScalarTy::Float);
                    let a = self.convert_val(fb, a, &target)?;
                    self.emit_ext_inst(fb, glsl450::ATAN, a.ty, &[a.id])
                } else if vals.len() == 2 {
                    let b = vals.pop().unwrap();
                    let a = vals.pop().unwrap();
                    let (a, b) = self.align_operands(fb, a, b)?;
                    self.emit_ext_inst(fb, glsl450::ATAN2, a.ty, &[a.id, b.id])
                } else {
                    Err("atan() expects 1 or 2 arguments".into())
                }
            }
            "abs" | "sign" => {
                if vals.len() != 1 {
                    return Err(format!("{name}() expects 1 argument"));
                }
                let a = vals.pop().unwrap();
                let op = match (name, a.ty.scalar_ty()) {
                    ("abs", Some(ScalarTy::Float)) => glsl450::F_ABS,
                    ("abs", Some(ScalarTy::Int)) => glsl450::S_ABS,
                    ("sign", Some(ScalarTy::Float)) => glsl450::F_SIGN,
                    ("sign", Some(ScalarTy::Int)) => glsl450::S_SIGN,
                    _ => return Err(format!("{name}() invalid operand {:?}", a.ty)),
                };
                self.emit_ext_inst(fb, op, a.ty, &[a.id])
            }
            "pow" => {
                if vals.len() != 2 {
                    return Err("pow() expects 2 arguments".into());
                }
                let b = vals.pop().unwrap();
                let a = vals.pop().unwrap();
                let (a, b) = self.align_operands(fb, a, b)?;
                self.emit_ext_inst(fb, glsl450::POW, a.ty, &[a.id, b.id])
            }
            "mod" => {
                if vals.len() != 2 {
                    return Err("mod() expects 2 arguments".into());
                }
                let b = vals.pop().unwrap();
                let a = vals.pop().unwrap();
                let (a, b) = self.align_operands(fb, a, b)?;
                let ty_id = self.spv_type(&a.ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst { opcode: opc::F_MOD, words: vec![ty_id, res, a.id, b.id] });
                Ok(Val { id: res, ty: a.ty, nonuniform: false, const_val: None })
            }
            "min" | "max" => {
                if vals.len() != 2 {
                    return Err(format!("{name}() expects 2 arguments"));
                }
                let b = vals.pop().unwrap();
                let a = vals.pop().unwrap();
                let (a, b) = self.align_operands(fb, a, b)?;
                let op = match (name, a.ty.scalar_ty()) {
                    ("min", Some(ScalarTy::Float)) => glsl450::F_MIN,
                    ("min", Some(ScalarTy::Int)) => glsl450::S_MIN,
                    ("min", Some(ScalarTy::Uint)) => glsl450::U_MIN,
                    ("max", Some(ScalarTy::Float)) => glsl450::F_MAX,
                    ("max", Some(ScalarTy::Int)) => glsl450::S_MAX,
                    ("max", Some(ScalarTy::Uint)) => glsl450::U_MAX,
                    _ => return Err(format!("{name}() invalid operand {:?}", a.ty)),
                };
                self.emit_ext_inst(fb, op, a.ty, &[a.id, b.id])
            }
            "clamp" => {
                if vals.len() != 3 {
                    return Err("clamp() expects 3 arguments".into());
                }
                let hi = vals.pop().unwrap();
                let lo = vals.pop().unwrap();
                let x = vals.pop().unwrap();
                let target = x.ty.clone();
                let lo = self.implicit_convert(fb, lo, &target)?;
                let hi = self.implicit_convert(fb, hi, &target)?;
                let op = match target.scalar_ty() {
                    Some(ScalarTy::Float) => glsl450::F_CLAMP,
                    Some(ScalarTy::Int) => glsl450::S_CLAMP,
                    Some(ScalarTy::Uint) => glsl450::U_CLAMP,
                    _ => return Err(format!("clamp() invalid operand {target:?}")),
                };
                self.emit_ext_inst(fb, op, target, &[x.id, lo.id, hi.id])
            }
            "mix" => {
                if vals.len() != 3 {
                    return Err("mix() expects 3 arguments".into());
                }
                let a = vals.pop().unwrap();
                let y = vals.pop().unwrap();
                let x = vals.pop().unwrap();
                let (x, y) = self.align_operands(fb, x, y)?;
                if a.ty.scalar_ty() == Some(ScalarTy::Bool) {
                    let cond = if a.ty.is_scalar() && x.ty.is_vec() {
                        self.splat_val(fb, a, x.ty.vec_len().unwrap())?
                    } else {
                        a
                    };
                    let ty_id = self.spv_type(&x.ty)?;
                    let res = self.alloc_id();
                    // GLSL mix(x, y, a): selects y when a is true, x when a is false.
                    fb.body.push(Inst {
                        opcode: opc::SELECT,
                        words: vec![ty_id, res, cond.id, y.id, x.id],
                    });
                    Ok(Val { id: res, ty: x.ty, nonuniform: false, const_val: None })
                } else {
                    let a = self.implicit_convert(fb, a, &x.ty)?;
                    self.emit_ext_inst(fb, glsl450::F_MIX, x.ty, &[x.id, y.id, a.id])
                }
            }
            "step" => {
                if vals.len() != 2 {
                    return Err("step() expects 2 arguments".into());
                }
                let x = vals.pop().unwrap();
                let edge = vals.pop().unwrap();
                let (edge, x) = self.align_operands(fb, edge, x)?;
                self.emit_ext_inst(fb, glsl450::STEP, x.ty, &[edge.id, x.id])
            }
            "smoothstep" => {
                if vals.len() != 3 {
                    return Err("smoothstep() expects 3 arguments".into());
                }
                let x = vals.pop().unwrap();
                let e1 = vals.pop().unwrap();
                let e0 = vals.pop().unwrap();
                let target = x.ty.with_scalar(ScalarTy::Float);
                let x = self.convert_val(fb, x, &target)?;
                let e0 = self.implicit_convert(fb, e0, &target)?;
                let e1 = self.implicit_convert(fb, e1, &target)?;
                self.emit_ext_inst(fb, glsl450::SMOOTH_STEP, target, &[e0.id, e1.id, x.id])
            }
            "fma" => {
                if vals.len() != 3 {
                    return Err("fma() expects 3 arguments".into());
                }
                let c = vals.pop().unwrap();
                let b = vals.pop().unwrap();
                let a = vals.pop().unwrap();
                let (a, b) = self.align_operands(fb, a, b)?;
                let c = self.implicit_convert(fb, c, &a.ty)?;
                self.emit_ext_inst(fb, glsl450::FMA, a.ty, &[a.id, b.id, c.id])
            }
            // ---- Geometric ----
            "dot" => {
                if vals.len() != 2 {
                    return Err("dot() expects 2 arguments".into());
                }
                let b = vals.pop().unwrap();
                let a = vals.pop().unwrap();
                let (a, b) = self.align_operands(fb, a, b)?;
                let f_ty = Ty::Scalar(ScalarTy::Float);
                let f_id = self.spv_type(&f_ty)?;
                let res = self.alloc_id();
                if a.ty.is_scalar() {
                    self.emit_op(fb, opc::F_MUL, vec![f_id, res, a.id, b.id], Some(res), true);
                } else {
                    self.emit_op(fb, opc::DOT, vec![f_id, res, a.id, b.id], Some(res), true);
                }
                Ok(Val { id: res, ty: f_ty, nonuniform: false, const_val: None })
            }
            "cross" => {
                if vals.len() != 2 {
                    return Err("cross() expects 2 arguments".into());
                }
                let b = vals.pop().unwrap();
                let a = vals.pop().unwrap();
                self.emit_ext_inst(fb, glsl450::CROSS, Ty::Vec(ScalarTy::Float, 3), &[a.id, b.id])
            }
            "length" => {
                if vals.len() != 1 {
                    return Err("length() expects 1 argument".into());
                }
                let a = vals.pop().unwrap();
                self.emit_ext_inst(fb, glsl450::LENGTH, Ty::Scalar(ScalarTy::Float), &[a.id])
            }
            "distance" => {
                if vals.len() != 2 {
                    return Err("distance() expects 2 arguments".into());
                }
                let b = vals.pop().unwrap();
                let a = vals.pop().unwrap();
                let (a, b) = self.align_operands(fb, a, b)?;
                self.emit_ext_inst(
                    fb,
                    glsl450::DISTANCE,
                    Ty::Scalar(ScalarTy::Float),
                    &[a.id, b.id],
                )
            }
            "reflect" => {
                if vals.len() != 2 {
                    return Err("reflect() expects 2 arguments".into());
                }
                let n = vals.pop().unwrap();
                let i = vals.pop().unwrap();
                let (i, n) = self.align_operands(fb, i, n)?;
                self.emit_ext_inst(fb, glsl450::REFLECT, i.ty, &[i.id, n.id])
            }
            "refract" => {
                if vals.len() != 3 {
                    return Err("refract() expects 3 arguments".into());
                }
                let eta = vals.pop().unwrap();
                let n = vals.pop().unwrap();
                let i = vals.pop().unwrap();
                let (i, n) = self.align_operands(fb, i, n)?;
                let eta = self.convert_val(fb, eta, &Ty::Scalar(ScalarTy::Float))?;
                self.emit_ext_inst(fb, glsl450::REFRACT, i.ty, &[i.id, n.id, eta.id])
            }
            "faceforward" => {
                if vals.len() != 3 {
                    return Err("faceforward() expects 3 arguments".into());
                }
                let nref = vals.pop().unwrap();
                let i = vals.pop().unwrap();
                let n = vals.pop().unwrap();
                self.emit_ext_inst(fb, glsl450::FACE_FORWARD, n.ty, &[n.id, i.id, nref.id])
            }
            // ---- Matrix ----
            "transpose" => {
                if vals.len() != 1 {
                    return Err("transpose() expects 1 argument".into());
                }
                let m = vals.pop().unwrap();
                let (c, r) = match m.ty {
                    Ty::Mat(c, r) => (c, r),
                    _ => return Err("transpose() expects a matrix".into()),
                };
                let out_ty = Ty::Mat(r, c);
                let out_id = self.spv_type(&out_ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst { opcode: opc::TRANSPOSE, words: vec![out_id, res, m.id] });
                Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
            }
            "determinant" => {
                if vals.len() != 1 {
                    return Err("determinant() expects 1 argument".into());
                }
                let m = vals.pop().unwrap();
                self.emit_ext_inst(fb, glsl450::DETERMINANT, Ty::Scalar(ScalarTy::Float), &[m.id])
            }
            "inverse" => {
                if vals.len() != 1 {
                    return Err("inverse() expects 1 argument".into());
                }
                let m = vals.pop().unwrap();
                self.emit_ext_inst(fb, glsl450::MATRIX_INVERSE, m.ty, &[m.id])
            }
            // ---- Vector relational ----
            "lessThan" | "lessThanEqual" | "greaterThan" | "greaterThanEqual" | "equal"
            | "notEqual" => {
                if vals.len() != 2 {
                    return Err(format!("{name}() expects 2 arguments"));
                }
                let b = vals.pop().unwrap();
                let a = vals.pop().unwrap();
                let (a, b) = self.align_operands(fb, a, b)?;
                let op = match name {
                    "lessThan" => BinOp::Lt,
                    "lessThanEqual" => BinOp::Le,
                    "greaterThan" => BinOp::Gt,
                    "greaterThanEqual" => BinOp::Ge,
                    "equal" => BinOp::Eq,
                    "notEqual" => BinOp::Ne,
                    _ => unreachable!(),
                };
                self.emit_componentwise_cmp(fb, op, a, b)
            }
            "any" | "all" => {
                if vals.len() != 1 {
                    return Err(format!("{name}() expects 1 argument"));
                }
                let a = vals.pop().unwrap();
                let out_ty = Ty::Scalar(ScalarTy::Bool);
                let out_id = self.spv_type(&out_ty)?;
                let res = self.alloc_id();
                let opcode = if name == "any" { opc::ANY } else { opc::ALL };
                fb.body.push(Inst { opcode, words: vec![out_id, res, a.id] });
                Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
            }
            "not" => {
                if vals.len() != 1 {
                    return Err("not() expects 1 argument".into());
                }
                let a = vals.pop().unwrap();
                let out_id = self.spv_type(&a.ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst { opcode: opc::LOGICAL_NOT, words: vec![out_id, res, a.id] });
                Ok(Val { id: res, ty: a.ty, nonuniform: false, const_val: None })
            }
            "isnan" | "isinf" => {
                if vals.len() != 1 {
                    return Err(format!("{name}() expects 1 argument"));
                }
                let a = vals.pop().unwrap();
                let out_ty = a.ty.with_scalar(ScalarTy::Bool);
                let out_id = self.spv_type(&out_ty)?;
                let res = self.alloc_id();
                let opcode = if name == "isnan" { opc::IS_NAN } else { opc::IS_INF };
                fb.body.push(Inst { opcode, words: vec![out_id, res, a.id] });
                Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
            }
            // ---- Bit / packing ----
            "bitCount" => {
                if vals.len() != 1 {
                    return Err("bitCount() expects 1 argument".into());
                }
                let a = vals.pop().unwrap();
                let out_ty = a.ty.with_scalar(ScalarTy::Int);
                let out_id = self.spv_type(&out_ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst { opcode: opc::BIT_COUNT, words: vec![out_id, res, a.id] });
                Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
            }
            "findLSB" => {
                if vals.len() != 1 {
                    return Err("findLSB() expects 1 argument".into());
                }
                let a = vals.pop().unwrap();
                let out_ty = a.ty.with_scalar(ScalarTy::Int);
                self.emit_ext_inst(fb, glsl450::FIND_I_LSB, out_ty, &[a.id])
            }
            "bitfieldExtract" => {
                if vals.len() != 3 {
                    return Err("bitfieldExtract() expects 3 arguments".into());
                }
                let bits = vals.pop().unwrap();
                let offset = vals.pop().unwrap();
                let val = vals.pop().unwrap();
                let ty_id = self.spv_type(&val.ty)?;
                let res = self.alloc_id();
                let opcode = match val.ty.scalar_ty() {
                    Some(ScalarTy::Int) => opc::BIT_FIELD_S_EXTRACT,
                    Some(ScalarTy::Uint) => opc::BIT_FIELD_U_EXTRACT,
                    _ => return Err("bitfieldExtract() expects int or uint".into()),
                };
                fb.body.push(Inst { opcode, words: vec![ty_id, res, val.id, offset.id, bits.id] });
                Ok(Val { id: res, ty: val.ty, nonuniform: false, const_val: None })
            }
            "bitfieldInsert" => {
                if vals.len() != 4 {
                    return Err("bitfieldInsert() expects 4 arguments".into());
                }
                let bits = vals.pop().unwrap();
                let offset = vals.pop().unwrap();
                let insert = vals.pop().unwrap();
                let base = vals.pop().unwrap();
                let insert = self.implicit_convert(fb, insert, &base.ty)?;
                let ty_id = self.spv_type(&base.ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst {
                    opcode: opc::BIT_FIELD_INSERT,
                    words: vec![ty_id, res, base.id, insert.id, offset.id, bits.id],
                });
                Ok(Val { id: res, ty: base.ty, nonuniform: false, const_val: None })
            }
            "floatBitsToInt" | "floatBitsToUint" | "intBitsToFloat" | "uintBitsToFloat" => {
                if vals.len() != 1 {
                    return Err(format!("{name}() expects 1 argument"));
                }
                let a = vals.pop().unwrap();
                let dst_sc = match name {
                    "floatBitsToInt" => ScalarTy::Int,
                    "floatBitsToUint" => ScalarTy::Uint,
                    _ => ScalarTy::Float,
                };
                let out_ty = a.ty.with_scalar(dst_sc);
                let out_id = self.spv_type(&out_ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst { opcode: opc::BITCAST, words: vec![out_id, res, a.id] });
                Ok(Val { id: res, ty: out_ty, nonuniform: a.nonuniform, const_val: None })
            }
            "packUnorm4x8" | "packSnorm4x8" | "packUnorm2x16" | "packSnorm2x16"
            | "packHalf2x16" => {
                if vals.len() != 1 {
                    return Err(format!("{name}() expects 1 argument"));
                }
                let a = vals.pop().unwrap();
                let op = match name {
                    "packUnorm4x8" => glsl450::PACK_UNORM_4X8,
                    "packSnorm4x8" => glsl450::PACK_SNORM_4X8,
                    "packUnorm2x16" => glsl450::PACK_UNORM_2X16,
                    "packSnorm2x16" => glsl450::PACK_SNORM_2X16,
                    "packHalf2x16" => glsl450::PACK_HALF_2X16,
                    _ => unreachable!(),
                };
                self.emit_ext_inst(fb, op, Ty::Scalar(ScalarTy::Uint), &[a.id])
            }
            "unpackUnorm4x8" | "unpackSnorm4x8" | "unpackUnorm2x16" | "unpackSnorm2x16"
            | "unpackHalf2x16" => {
                if vals.len() != 1 {
                    return Err(format!("{name}() expects 1 argument"));
                }
                let a = vals.pop().unwrap();
                let a = self.convert_val(fb, a, &Ty::Scalar(ScalarTy::Uint))?;
                let (op, out_len) = match name {
                    "unpackUnorm4x8" => (glsl450::UNPACK_UNORM_4X8, 4),
                    "unpackSnorm4x8" => (glsl450::UNPACK_SNORM_4X8, 4),
                    "unpackUnorm2x16" => (glsl450::UNPACK_UNORM_2X16, 2),
                    "unpackSnorm2x16" => (glsl450::UNPACK_SNORM_2X16, 2),
                    "unpackHalf2x16" => (glsl450::UNPACK_HALF_2X16, 2),
                    _ => unreachable!(),
                };
                self.emit_ext_inst(fb, op, Ty::Vec(ScalarTy::Float, out_len), &[a.id])
            }
            // ---- Derivatives ----
            "dFdx" | "dFdy" | "fwidth" | "dFdxFine" | "dFdyFine" | "fwidthFine" | "dFdxCoarse"
            | "dFdyCoarse" | "fwidthCoarse" => {
                if vals.len() != 1 {
                    return Err(format!("{name}() expects 1 argument"));
                }
                let a = vals.pop().unwrap();
                let ty_id = self.spv_type(&a.ty)?;
                let res = self.alloc_id();
                let opcode = match name {
                    "dFdx" => opc::D_PDX,
                    "dFdy" => opc::D_PDY,
                    "fwidth" => opc::FWIDTH,
                    "dFdxFine" => {
                        self.add_cap(cap::DERIVATIVE_CONTROL);
                        opc::D_PDX_FINE
                    }
                    "dFdyFine" => {
                        self.add_cap(cap::DERIVATIVE_CONTROL);
                        opc::D_PDY_FINE
                    }
                    "fwidthFine" => {
                        self.add_cap(cap::DERIVATIVE_CONTROL);
                        opc::FWIDTH_FINE
                    }
                    "dFdxCoarse" => {
                        self.add_cap(cap::DERIVATIVE_CONTROL);
                        opc::D_PDX_COARSE
                    }
                    "dFdyCoarse" => {
                        self.add_cap(cap::DERIVATIVE_CONTROL);
                        opc::D_PDY_COARSE
                    }
                    "fwidthCoarse" => {
                        self.add_cap(cap::DERIVATIVE_CONTROL);
                        opc::FWIDTH_COARSE
                    }
                    _ => unreachable!(),
                };
                fb.body.push(Inst { opcode, words: vec![ty_id, res, a.id] });
                Ok(Val { id: res, ty: a.ty, nonuniform: false, const_val: None })
            }
            // ---- Subpass input ----
            "subpassLoad" => {
                if vals.len() != 1 {
                    return Err("subpassLoad() expects 1 argument".into());
                }
                let img = vals.pop().unwrap();
                let st = match img.ty {
                    Ty::Image { sampled_ty, .. } => sampled_ty,
                    _ => return Err("subpassLoad() expects subpassInput".into()),
                };
                let zero = self.const_int(0)?;
                let ivec2_ty = self.spv_type(&Ty::Vec(ScalarTy::Int, 2))?;
                let coord = self.const_composite(ivec2_ty, vec![zero, zero]);
                let out_ty = Ty::Vec(st, 4);
                let out_id = self.spv_type(&out_ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst {
                    opcode: opc::IMAGE_READ,
                    words: vec![out_id, res, img.id, coord],
                });
                Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
            }
            // ---- Texture / image sampling & queries ----
            "texture" => {
                if vals.len() != 2 && vals.len() != 3 {
                    return Err("texture() expects 2 or 3 arguments".into());
                }
                let sampled = &vals[0];
                let st = match sampled.ty {
                    Ty::SampledImage { sampled_ty, .. } => sampled_ty,
                    _ => return Err("texture() expects a sampler".into()),
                };
                let out_ty = Ty::Vec(st, 4);
                let out_id = self.spv_type(&out_ty)?;
                let res = self.alloc_id();
                let mut words = vec![out_id, res, sampled.id, vals[1].id];
                if vals.len() == 3 {
                    words.push(img_op::BIAS);
                    words.push(vals[2].id);
                }
                fb.body.push(Inst { opcode: opc::IMAGE_SAMPLE_IMPLICIT_LOD, words });
                Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
            }
            "textureLod" => {
                if vals.len() != 3 {
                    return Err("textureLod() expects 3 arguments".into());
                }
                let sampled = &vals[0];
                let st = match sampled.ty {
                    Ty::SampledImage { sampled_ty, .. } => sampled_ty,
                    _ => return Err("textureLod() expects a sampler".into()),
                };
                let lod = self.convert_val(fb, vals[2].clone(), &Ty::Scalar(ScalarTy::Float))?;
                let out_ty = Ty::Vec(st, 4);
                let out_id = self.spv_type(&out_ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst {
                    opcode: opc::IMAGE_SAMPLE_EXPLICIT_LOD,
                    words: vec![out_id, res, sampled.id, vals[1].id, img_op::LOD, lod.id],
                });
                Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
            }
            "textureLodOffset" => {
                if vals.len() != 4 {
                    return Err("textureLodOffset() expects 4 arguments".into());
                }
                let sampled = &vals[0];
                let st = match sampled.ty {
                    Ty::SampledImage { sampled_ty, .. } => sampled_ty,
                    _ => return Err("textureLodOffset() expects a sampler".into()),
                };
                let lod = self.convert_val(fb, vals[2].clone(), &Ty::Scalar(ScalarTy::Float))?;
                let off_id = if let Some(ref cv) = vals[3].const_val {
                    self.const_val_to_id(cv)?
                } else {
                    vals[3].id
                };
                let out_ty = Ty::Vec(st, 4);
                let out_id = self.spv_type(&out_ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst {
                    opcode: opc::IMAGE_SAMPLE_EXPLICIT_LOD,
                    words: vec![
                        out_id,
                        res,
                        sampled.id,
                        vals[1].id,
                        img_op::LOD | img_op::CONST_OFFSET,
                        lod.id,
                        off_id,
                    ],
                });
                Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
            }
            "textureProj" => {
                if vals.len() != 2 {
                    return Err("textureProj() expects 2 arguments".into());
                }
                let sampled = &vals[0];
                let st = match sampled.ty {
                    Ty::SampledImage { sampled_ty, .. } => sampled_ty,
                    _ => return Err("textureProj() expects a sampler".into()),
                };
                let out_ty = Ty::Vec(st, 4);
                let out_id = self.spv_type(&out_ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst {
                    opcode: opc::IMAGE_SAMPLE_PROJ_IMPLICIT_LOD,
                    words: vec![out_id, res, sampled.id, vals[1].id],
                });
                Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
            }
            "textureGrad" => {
                if vals.len() != 4 {
                    return Err("textureGrad() expects 4 arguments".into());
                }
                let sampled = &vals[0];
                let st = match sampled.ty {
                    Ty::SampledImage { sampled_ty, .. } => sampled_ty,
                    _ => return Err("textureGrad() expects a sampler".into()),
                };
                let out_ty = Ty::Vec(st, 4);
                let out_id = self.spv_type(&out_ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst {
                    opcode: opc::IMAGE_SAMPLE_EXPLICIT_LOD,
                    words: vec![
                        out_id,
                        res,
                        sampled.id,
                        vals[1].id,
                        img_op::GRAD,
                        vals[2].id,
                        vals[3].id,
                    ],
                });
                Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
            }
            "textureGather" => {
                if vals.len() != 2 && vals.len() != 3 {
                    return Err("textureGather() expects 2 or 3 arguments".into());
                }
                let sampled = &vals[0];
                let st = match sampled.ty {
                    Ty::SampledImage { sampled_ty, .. } => sampled_ty,
                    _ => return Err("textureGather() expects a sampler".into()),
                };
                let comp = if vals.len() == 3 {
                    self.convert_val(fb, vals[2].clone(), &Ty::Scalar(ScalarTy::Int))?.id
                } else {
                    self.const_int(0)?
                };
                let out_ty = Ty::Vec(st, 4);
                let out_id = self.spv_type(&out_ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst {
                    opcode: opc::IMAGE_GATHER,
                    words: vec![out_id, res, sampled.id, vals[1].id, comp],
                });
                Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
            }
            "texelFetch" => {
                if vals.len() != 3 {
                    return Err("texelFetch() expects 3 arguments".into());
                }
                let (img_id, img_ty) = self.extract_image_from_sampled(fb, &vals[0])?;
                let st = match img_ty {
                    Ty::Image { sampled_ty, .. } => sampled_ty,
                    _ => return Err("texelFetch() expects a sampler".into()),
                };
                let lod = self.convert_val(fb, vals[2].clone(), &Ty::Scalar(ScalarTy::Int))?;
                let out_ty = Ty::Vec(st, 4);
                let out_id = self.spv_type(&out_ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst {
                    opcode: opc::IMAGE_FETCH,
                    words: vec![out_id, res, img_id, vals[1].id, img_op::LOD, lod.id],
                });
                Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
            }
            "textureSize" => {
                if vals.len() != 2 {
                    return Err("textureSize() expects 2 arguments".into());
                }
                self.add_cap(cap::IMAGE_QUERY);
                let (img_id, img_ty) = self.extract_image_from_sampled(fb, &vals[0])?;
                let dim = match img_ty {
                    Ty::Image { dim, .. } => dim,
                    _ => return Err("textureSize() expects a sampler".into()),
                };
                let lod = self.convert_val(fb, vals[1].clone(), &Ty::Scalar(ScalarTy::Int))?;
                let out_ty = Ty::Vec(ScalarTy::Int, dim.size_vec_len());
                let out_id = self.spv_type(&out_ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst {
                    opcode: opc::IMAGE_QUERY_SIZE_LOD,
                    words: vec![out_id, res, img_id, lod.id],
                });
                Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
            }
            "textureQueryLod" => {
                if vals.len() != 2 {
                    return Err("textureQueryLod() expects 2 arguments".into());
                }
                self.add_cap(cap::IMAGE_QUERY);
                let out_ty = Ty::Vec(ScalarTy::Float, 2);
                let out_id = self.spv_type(&out_ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst {
                    opcode: opc::IMAGE_QUERY_LOD,
                    words: vec![out_id, res, vals[0].id, vals[1].id],
                });
                Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
            }
            "textureQueryLevels" => {
                if vals.len() != 1 {
                    return Err("textureQueryLevels() expects 1 argument".into());
                }
                self.add_cap(cap::IMAGE_QUERY);
                let (img_id, _) = self.extract_image_from_sampled(fb, &vals[0])?;
                let out_ty = Ty::Scalar(ScalarTy::Int);
                let out_id = self.spv_type(&out_ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst {
                    opcode: opc::IMAGE_QUERY_LEVELS,
                    words: vec![out_id, res, img_id],
                });
                Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
            }
            "imageLoad" => {
                if vals.len() != 2 {
                    return Err("imageLoad() expects 2 arguments".into());
                }
                let st = match vals[0].ty {
                    Ty::Image { sampled_ty, .. } => sampled_ty,
                    _ => return Err("imageLoad() expects an image".into()),
                };
                let out_ty = Ty::Vec(st, 4);
                let out_id = self.spv_type(&out_ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst {
                    opcode: opc::IMAGE_READ,
                    words: vec![out_id, res, vals[0].id, vals[1].id],
                });
                Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
            }
            "imageStore" => {
                if vals.len() != 3 {
                    return Err("imageStore() expects 3 arguments".into());
                }
                fb.body.push(Inst {
                    opcode: opc::IMAGE_WRITE,
                    words: vec![vals[0].id, vals[1].id, vals[2].id],
                });
                Ok(Val { id: 0, ty: Ty::Void, nonuniform: false, const_val: None })
            }
            "imageSize" => {
                if vals.len() != 1 {
                    return Err("imageSize() expects 1 argument".into());
                }
                self.add_cap(cap::IMAGE_QUERY);
                let dim = match vals[0].ty {
                    Ty::Image { dim, .. } => dim,
                    _ => return Err("imageSize() expects an image".into()),
                };
                let out_ty = Ty::Vec(ScalarTy::Int, dim.size_vec_len());
                let out_id = self.spv_type(&out_ty)?;
                let res = self.alloc_id();
                fb.body.push(Inst {
                    opcode: opc::IMAGE_QUERY_SIZE,
                    words: vec![out_id, res, vals[0].id],
                });
                Ok(Val { id: res, ty: out_ty, nonuniform: false, const_val: None })
            }
            _ => Err(format!("unknown function '{name}'")),
        }
    }

    // ---- Final SPIR-V binary serialization ----

    fn assemble_module(&mut self) -> Vec<u32> {
        let mut out = Vec::with_capacity(512);
        let version = match self.target {
            SpirvTarget::Vulkan11 => SPV_VERSION_1_3,
            SpirvTarget::Vulkan13 => SPV_VERSION_1_6,
        };
        // Header
        out.push(SPV_MAGIC);
        out.push(version);
        out.push(0); // generator magic
        out.push(self.next_id);
        out.push(0); // schema

        // 1. Capabilities
        for &c in &self.capabilities {
            Inst { opcode: opc::CAPABILITY, words: vec![c] }.encode(&mut out);
        }
        // 2. Extensions
        for ext in &self.extensions {
            Inst { opcode: opc::EXTENSION, words: encode_string(ext) }.encode(&mut out);
        }
        // 3. ExtInstImport
        let mut ext_words = vec![self.glsl_ext_id];
        ext_words.extend_from_slice(&encode_string("GLSL.std.450"));
        Inst { opcode: opc::EXT_INST_IMPORT, words: ext_words }.encode(&mut out);
        // 4. MemoryModel (Logical, GLSL450)
        Inst { opcode: opc::MEMORY_MODEL, words: vec![0, 1] }.encode(&mut out);
        // 5. EntryPoint
        let exec_model = match self.stage {
            ShaderStage::Vertex => em::VERTEX,
            ShaderStage::Fragment => em::FRAGMENT,
            ShaderStage::Compute => em::GL_COMPUTE,
        };
        let mut ep_words = vec![exec_model, self.main_id];
        ep_words.extend_from_slice(&encode_string("main"));
        let mut ep_iface = Vec::new();
        let mut ep_seen = HashSet::new();
        for &id in &self.declared_io {
            if ep_seen.insert(id) {
                ep_iface.push(id);
            }
        }
        if self.target == SpirvTarget::Vulkan13 {
            // SPIR-V 1.4+ requires ALL statically accessed global variables in OpEntryPoint.
            for &id in &self.referenced_globals {
                if ep_seen.insert(id) {
                    ep_iface.push(id);
                }
            }
        }
        ep_words.extend_from_slice(&ep_iface);
        Inst { opcode: opc::ENTRY_POINT, words: ep_words }.encode(&mut out);
        // 6. ExecutionModes
        match self.stage {
            ShaderStage::Vertex => {}
            ShaderStage::Fragment => {
                Inst {
                    opcode: opc::EXECUTION_MODE,
                    words: vec![self.main_id, emode::ORIGIN_UPPER_LEFT],
                }
                .encode(&mut out);
                if self.uses_frag_depth {
                    Inst {
                        opcode: opc::EXECUTION_MODE,
                        words: vec![self.main_id, emode::DEPTH_REPLACING],
                    }
                    .encode(&mut out);
                }
            }
            ShaderStage::Compute => {
                Inst {
                    opcode: opc::EXECUTION_MODE,
                    words: vec![
                        self.main_id,
                        emode::LOCAL_SIZE,
                        self.local_size[0],
                        self.local_size[1],
                        self.local_size[2],
                    ],
                }
                .encode(&mut out);
            }
        }
        // 7. Annotations (Decorations)
        for inst in &self.decorations {
            inst.encode(&mut out);
        }
        // 8. Types, Constants, Global Variables
        for inst in &self.type_const_global {
            inst.encode(&mut out);
        }
        // 9. Functions
        for f in &self.functions_code {
            for inst in f {
                inst.encode(&mut out);
            }
        }
        out
    }
}

fn parse_sampler_ctor(name: &str) -> Option<(ScalarTy, ImgDim)> {
    match name {
        "sampler2D" => Some((ScalarTy::Float, ImgDim::D2)),
        "sampler3D" => Some((ScalarTy::Float, ImgDim::D3)),
        "samplerCube" => Some((ScalarTy::Float, ImgDim::Cube)),
        "isampler2D" => Some((ScalarTy::Int, ImgDim::D2)),
        "isampler3D" => Some((ScalarTy::Int, ImgDim::D3)),
        "isamplerCube" => Some((ScalarTy::Int, ImgDim::Cube)),
        "usampler2D" => Some((ScalarTy::Uint, ImgDim::D2)),
        "usampler3D" => Some((ScalarTy::Uint, ImgDim::D3)),
        "usamplerCube" => Some((ScalarTy::Uint, ImgDim::Cube)),
        _ => None,
    }
}

fn parse_swizzle(field: &str, vec_len: u8) -> Result<Vec<u32>, String> {
    if field.is_empty() || field.len() > 4 {
        return Err(format!("invalid swizzle '.{field}'"));
    }
    let mut set_kind = 0u8;
    let mut indices = Vec::with_capacity(field.len());
    for b in field.bytes() {
        let (idx, kind) = match b {
            b'x' => (0u32, 1u8),
            b'y' => (1, 1),
            b'z' => (2, 1),
            b'w' => (3, 1),
            b'r' => (0, 2),
            b'g' => (1, 2),
            b'b' => (2, 2),
            b'a' => (3, 2),
            b's' => (0, 3),
            b't' => (1, 3),
            b'p' => (2, 3),
            b'q' => (3, 3),
            _ => return Err(format!("invalid swizzle component '{}' in '.{field}'", b as char)),
        };
        if set_kind != 0 && set_kind != kind {
            return Err(format!("mixed swizzle sets in '.{field}'"));
        }
        set_kind = kind;
        if idx >= u32::from(vec_len) {
            return Err(format!("swizzle '.{field}' out of bounds for vec{vec_len}"));
        }
        indices.push(idx);
    }
    Ok(indices)
}

fn common_arith_ty(a: &Ty, b: &Ty) -> Result<Ty, String> {
    if a == b {
        return Ok(a.clone());
    }
    let sc = match (a.scalar_ty(), b.scalar_ty()) {
        (Some(ScalarTy::Float), _) | (_, Some(ScalarTy::Float)) => ScalarTy::Float,
        (Some(ScalarTy::Uint), _) | (_, Some(ScalarTy::Uint)) => ScalarTy::Uint,
        (Some(ScalarTy::Int), _) | (_, Some(ScalarTy::Int)) => ScalarTy::Int,
        (Some(ScalarTy::Bool), Some(ScalarTy::Bool)) => ScalarTy::Bool,
        _ => return Err(format!("incompatible types {a:?} and {b:?}")),
    };
    let len = a.vec_len().unwrap_or(1).max(b.vec_len().unwrap_or(1));
    Ok(if len == 1 { Ty::Scalar(sc) } else { Ty::Vec(sc, len) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_minimal_vertex_and_fragment_for_both_targets() {
        let vs = "#version 450\nvoid main() { gl_Position = vec4(0.0); }\n";
        let fs = "#version 450\nlayout(location = 0) out vec4 o;\nvoid main() { o = vec4(1.0); }\n";
        for (stage, src) in [(ShaderStage::Vertex, vs), (ShaderStage::Fragment, fs)] {
            for (target, ver) in
                [(SpirvTarget::Vulkan11, SPV_VERSION_1_3), (SpirvTarget::Vulkan13, SPV_VERSION_1_6)]
            {
                let words = compile_glsl(stage, src, target).expect("compile");
                assert!(words.len() > 5);
                assert_eq!(words[0], SPV_MAGIC);
                assert_eq!(words[1], ver);
            }
        }
    }

    #[test]
    fn strips_input_attachment_index_only_on_depth_uz() {
        let fs = "\
#version 450
layout(input_attachment_index = 0, set = 2, binding = 0) uniform subpassInput uFb;
layout(input_attachment_index = 7, set = 2, binding = 1) uniform subpassInput uZ;
layout(location = 0) out vec4 o;
void main() {
  if (gl_FragCoord.z < subpassLoad(uZ).r) discard;
  o = subpassLoad(uFb);
}
";
        let words =
            compile_glsl(ShaderStage::Fragment, fs, SpirvTarget::Vulkan13).expect("compile");
        let mut ia_indices = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = words[i] & 0xFFFF;
            if op == opc::DECORATE && wc == 4 && words[i + 2] == dec::INPUT_ATTACHMENT_INDEX {
                ia_indices.push(words[i + 3]);
            }
            i += wc;
        }
        assert_eq!(ia_indices, vec![0]);
    }

    #[test]
    fn preprocessor_handles_macros_and_conditionals() {
        let src = "\
#version 450
#define SCALE 2.0
#define MUL_ADD(a, b, c) ((a) * (b) + (c))
#define ENABLE_BIAS 1
layout(location = 0) out vec4 o;
void main() {
#if ENABLE_BIAS
  float v = MUL_ADD(0.25, SCALE, 0.5);
#else
  float v = 0.0;
#endif
  o = vec4(v);
}
#undef MUL_ADD
";
        let words =
            compile_glsl(ShaderStage::Fragment, src, SpirvTarget::Vulkan11).expect("compile");
        assert_eq!(words[0], SPV_MAGIC);
    }

    #[test]
    fn emits_descriptor_indexing_extension_only_for_vulkan11() {
        let fs = "\
#version 450
#extension GL_EXT_nonuniform_qualifier : require
layout(push_constant, std430) uniform Push { uvec4 tex; } pc;
layout(set = 0, binding = 0) uniform texture2D uTex2D[];
layout(set = 0, binding = 1) uniform sampler uSmp[];
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 o;
void main() {
  o = texture(sampler2D(uTex2D[nonuniformEXT(pc.tex.x)], uSmp[nonuniformEXT(pc.tex.y)]), uv);
}
";
        let has_ext = |words: &[u32]| {
            let mut i = 5;
            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                if (words[i] & 0xFFFF) == opc::EXTENSION {
                    return true;
                }
                i += wc;
            }
            false
        };
        let w11 = compile_glsl(ShaderStage::Fragment, fs, SpirvTarget::Vulkan11).expect("vk11");
        let w13 = compile_glsl(ShaderStage::Fragment, fs, SpirvTarget::Vulkan13).expect("vk13");
        assert!(has_ext(&w11));
        assert!(!has_ext(&w13));
    }

    #[test]
    fn push_block_std430_offsets_match_256_byte_layout() {
        let vs = "\
#version 450
layout(push_constant, std430) uniform Push {
  mat4 mvp;
  vec2 vp;
  uvec2 bump3;
  uvec4 tex;
  uint tfactor;
  uint bumpl[3];
  float alpha_ref;
  uint flags;
  float zscale;
  uint fog_color;
  vec4 fog;
  uint psc[20];
  vec4 scr;
  uvec4 bump;
} pc;
void main() {
  gl_Position = pc.mvp * vec4(pc.vp, pc.zscale, 1.0);
}
";
        let words = compile_glsl(ShaderStage::Vertex, vs, SpirvTarget::Vulkan13).expect("compile");
        let mut offsets = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = words[i] & 0xFFFF;
            if op == opc::MEMBER_DECORATE && wc == 5 && words[i + 3] == dec::OFFSET {
                offsets.push((words[i + 2], words[i + 4]));
            }
            i += wc;
        }
        assert_eq!(
            offsets,
            vec![
                (0, 0),
                (1, 64),
                (2, 72),
                (3, 80),
                (4, 96),
                (5, 100),
                (6, 112),
                (7, 116),
                (8, 120),
                (9, 124),
                (10, 128),
                (11, 144),
                (12, 224),
                (13, 240),
            ]
        );
    }

    #[test]
    fn compute_shader_emits_local_size_and_storage_buffers() {
        let cs = "\
#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0, std430) readonly buffer In { uint a[4]; } inp;
layout(set = 0, binding = 1, std430) writeonly buffer Out { uint b[]; } outp;
void main() {
  uint idx = gl_GlobalInvocationID.x;
  outp.b[idx] = inp.a[idx & 3u];
}
";
        let words = compile_glsl(ShaderStage::Compute, cs, SpirvTarget::Vulkan11).expect("compile");
        let mut found_local_size = false;
        let mut i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = words[i] & 0xFFFF;
            if op == opc::EXECUTION_MODE
                && wc == 6
                && words[i + 2] == emode::LOCAL_SIZE
                && words[i + 3] == 8
                && words[i + 4] == 8
                && words[i + 5] == 1
            {
                found_local_size = true;
            }
            i += wc;
        }
        assert!(found_local_size);
    }

    #[test]
    fn validates_generated_shaders_with_spirv_val() {
        use std::io::Write as _;
        use std::process::{Command, Stdio};

        let has_val = Command::new("spirv-val")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());

        let check = |name: &str, stage: ShaderStage, src: &str, target: SpirvTarget| {
            let words = compile_glsl(stage, src, target)
                .unwrap_or_else(|e| panic!("compile {name} ({target:?}) failed: {e}"));
            if !has_val {
                return;
            }
            let env = match target {
                SpirvTarget::Vulkan11 => "vulkan1.1",
                SpirvTarget::Vulkan13 => "vulkan1.3",
            };
            let mut child = Command::new("spirv-val")
                .args(["--target-env", env, "-"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn spirv-val");
            {
                let mut stdin = child.stdin.take().unwrap();
                for &w in &words {
                    stdin.write_all(&w.to_le_bytes()).unwrap();
                }
            }
            let out = child.wait_with_output().unwrap();
            assert!(
                out.status.success(),
                "spirv-val failed for {name} ({env}):\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        };

        let opts = crate::shader::ShaderGenOpts::default();
        let vs_prog = crate::shader::uber::uber_gen_vs(&crate::shader::uber::UberVsCfg {
            set: 3,
            fixed_function: false,
            opts,
        });
        let vs_ff = crate::shader::uber::uber_gen_vs(&crate::shader::uber::UberVsCfg {
            set: 3,
            fixed_function: true,
            opts,
        });
        let fs_fast = crate::shader::uber::uber_gen_fs(&crate::shader::uber::UberFsCfg {
            set: 3,
            depth: 0,
            full: false,
            opts,
        });
        let fs_full = crate::shader::uber::uber_gen_fs(&crate::shader::uber::UberFsCfg {
            set: 3,
            depth: 0,
            full: true,
            opts,
        });
        let fs_wbuf = crate::shader::uber::uber_gen_fs(&crate::shader::uber::UberFsCfg {
            set: 3,
            depth: 3,
            full: true,
            opts,
        });
        let fs_zcut = crate::shader::uber::uber_gen_fs(&crate::shader::uber::UberFsCfg {
            set: 3,
            depth: 1,
            full: false,
            opts,
        });

        for target in [SpirvTarget::Vulkan13, SpirvTarget::Vulkan11] {
            check("uber_vs_prog", ShaderStage::Vertex, &vs_prog, target);
            check("uber_vs_ff", ShaderStage::Vertex, &vs_ff, target);
            check("uber_fs_fast", ShaderStage::Fragment, &fs_fast, target);
            check("uber_fs_full", ShaderStage::Fragment, &fs_full, target);
            check("uber_fs_wbuf", ShaderStage::Fragment, &fs_wbuf, target);
            check("uber_fs_zcut", ShaderStage::Fragment, &fs_zcut, target);
        }

        // Verify Wave 4A GLSL builtins: bitCount, findLSB, dFdxCoarse/dFdyCoarse,
        // roundEven, fma, gl_FrontFacing, noperspective, precise, and uZ depth load.
        let wave4a_fs = "\
#version 450
layout(location = 0) noperspective in vec2 vSnap;
layout(location = 1) in vec4 vCyl;
layout(input_attachment_index = 7, set = 2, binding = 1) uniform subpassInput uZ;
layout(location = 0) out vec4 oColor;
void main() {
  precise vec4 a = vec4(vSnap, vCyl.xy);
  precise vec4 b = vec4(1.0, 2.0, 3.0, 4.0);
  precise vec4 p = a * b;
  precise vec4 e = fma(a, b, -p);
  vec2 da = abs(dFdxCoarse(vCyl.xy)) + abs(dFdyCoarse(vCyl.xy));
  float d = clamp(roundEven(gl_FragCoord.z * 16777215.0), 0.0, 16777215.0);
  precise float zq = d * uintBitsToFloat(0x33800000u);
  precise float zr = zq + uintBitsToFloat(max(floatBitsToUint(zq), 0x0C000000u) - 0x0C000000u);
  gl_FragDepth = bitCount(uint(d)) == 1u ? uintBitsToFloat(floatBitsToUint(zr) + 1u) : zr;
  int lsb = findLSB(uint(d) | 1u);
  if (gl_FragCoord.z < subpassLoad(uZ).r - 4.0 / 16777215.0) discard;
  oColor = gl_FrontFacing ? vec4(da, float(lsb), e.x) : vec4(0.0);
}
";
        for target in [SpirvTarget::Vulkan13, SpirvTarget::Vulkan11] {
            check("wave4a_builtins_fs", ShaderStage::Fragment, wave4a_fs, target);
        }

        // Validate Wave 4A generated shader variants end-to-end through spirv-val:
        // uber 2D/psprite/empty/border_two/lod_bias/fognan/zinv, psh with two_d,
        // two_side, cylwrap, shadow_col, yuv, conv, border_two, zcut, sblend 3 & 5,
        // wbuf+zeq, plus vsh/ffhw with zinv+fognan+psize.
        let opts_w4 = crate::shader::ShaderGenOpts {
            zinv: true,
            fognan: true,
            border_two: true,
            ..crate::shader::ShaderGenOpts::default()
        };
        let vs_uber_w4 = crate::shader::uber::uber_gen_vs(&crate::shader::uber::UberVsCfg {
            set: 3,
            fixed_function: false,
            opts: opts_w4,
        });
        let vs_uber_ff_w4 = crate::shader::uber::uber_gen_vs(&crate::shader::uber::UberVsCfg {
            set: 3,
            fixed_function: true,
            opts: opts_w4,
        });
        let fs_uber_2d = crate::shader::uber::uber_gen_fs_with_form(
            3,
            crate::shader::uber::UBER_Z,
            crate::shader::uber::UBER_2D | crate::shader::uber::UBER_PSPRITE,
            opts_w4,
        );
        let fs_uber_empty = crate::shader::uber::uber_gen_fs_empty(opts_w4);
        let opts_lodb = crate::shader::ShaderGenOpts {
            fixed_slots: true,
            lod_bias: true,
            ..crate::shader::ShaderGenOpts::default()
        };
        let fs_uber_lodb = crate::shader::uber::uber_gen_fs_with_form(
            3,
            crate::shader::uber::UBER_Z,
            crate::shader::uber::UBER_FULL,
            opts_lodb,
        );

        let mut psh_w4 = crate::shader::psh::PshKey {
            count: 1,
            tex_modes: crate::shader::psh::PST_PROJECT2D
                | (crate::shader::psh::PST_PROJECT2D << 5)
                | (crate::shader::psh::PST_DOT_STR_3D << 10),
            final_abcd: 0x0C00_0000,
            final_efg: 0x0000_1C00,
            two_side: 1,
            fog: 2,
            shadow: 0x72, // stage 1 shadow with func 7
            shadow_fmt: 1 << 2,
            shadow_col: 1 << 1, // D24S8 in color target
            vol: crate::shader::psh::PSH_CONV | crate::shader::psh::PSH_ZCUT,
            input_tex: 0x00C0_0000, // cylwrap U+V on stage 0
            compare: crate::shader::psh::psh_border_bit(0) | crate::shader::psh::psh_tkind_bit(2),
            sblend: 3, // 2-pass GPU signed blend
            ..crate::shader::psh::PshKey::default()
        };
        psh_w4.rgb_in[0] = 0x0804_0905;
        psh_w4.rgb_out[0] = 0x0000_000C;
        psh_w4.alpha_in[0] = 0x1814_1915;
        psh_w4.alpha_out[0] = 0x0000_000C;
        psh_w4.set_yuv(0x11); // stage 0 YUV + output YUV->RGB
        let psh_src_w4 = crate::shader::psh::psh_gen_fs(&psh_w4, opts_w4).glsl;

        let mut psh_2d = crate::shader::psh::PshKey {
            count: 1,
            tex_modes: crate::shader::psh::PST_PROJECT2D,
            final_abcd: 0x0C00_0000,
            final_efg: 0x0000_1C00,
            two_d: 1 | crate::shader::psh::psh_2d_mix(0x302, 0x303, 0x8006),
            sblend: 5, // 16-bit R5G6B5 fade pass 1
            ..crate::shader::psh::PshKey::default()
        };
        psh_2d.rgb_in[0] = 0x0804_0000;
        psh_2d.rgb_out[0] = 0x0000_000C;
        psh_2d.alpha_in[0] = 0x1814_0000;
        psh_2d.alpha_out[0] = 0x0000_000C;
        let psh_src_2d = crate::shader::psh::psh_gen_fs(&psh_2d, opts_w4).glsl;

        let psh_wbuf_zeq = crate::shader::psh::PshKey {
            count: 1,
            final_abcd: 0x0400_0000,
            final_efg: 0x0000_1400,
            wbuf: 1,
            fbfetch: crate::shader::FB_ZEQ24,
            ..crate::shader::psh::PshKey::default()
        };
        let psh_src_wbuf_zeq = crate::shader::psh::psh_gen_fs(&psh_wbuf_zeq, opts_w4).glsl;

        let psh_src_lodb = {
            let mut k = psh_2d;
            k.sblend = 0;
            crate::shader::psh::psh_gen_fs(&k, opts_lodb).glsl
        };

        // Vertex shader with MOV oPos, v0 + psize + zinv + fognan
        let vk_w4 =
            crate::shader::vsh::VshKey { in_mask: 1, ..crate::shader::vsh::VshKey::default() };
        let mov_pos_slot = [0x0000_0000u32, 0x0020_001B, 0x0836_106C, 0x2070_F801];
        let vsh_src_w4 = crate::shader::vsh::vsh_gen_vs_pts(&[mov_pos_slot], &vk_w4, 24, opts_w4)
            .expect("vsh_gen_vs_pts");

        let ffhw_k = crate::shader::ff::FfhwKey::default();
        let ffhw_src_w4 =
            crate::shader::ff::ffhw_gen_vs_from_key_pts(&ffhw_k, &vk_w4, true, opts_w4);

        for target in [SpirvTarget::Vulkan13, SpirvTarget::Vulkan11] {
            check("uber_vs_w4", ShaderStage::Vertex, &vs_uber_w4, target);
            check("uber_vs_ff_w4", ShaderStage::Vertex, &vs_uber_ff_w4, target);
            check("uber_fs_2d_w4", ShaderStage::Fragment, &fs_uber_2d, target);
            check("uber_fs_empty_w4", ShaderStage::Fragment, &fs_uber_empty, target);
            check("uber_fs_lodb_w4", ShaderStage::Fragment, &fs_uber_lodb, target);
            check("psh_w4_all", ShaderStage::Fragment, &psh_src_w4, target);
            check("psh_2d_fade", ShaderStage::Fragment, &psh_src_2d, target);
            check("psh_wbuf_zeq", ShaderStage::Fragment, &psh_src_wbuf_zeq, target);
            check("psh_lodb_w4", ShaderStage::Fragment, &psh_src_lodb, target);
            check("vsh_w4_pts_zinv", ShaderStage::Vertex, &vsh_src_w4, target);
            check("ffhw_w4_pts_zinv", ShaderStage::Vertex, &ffhw_src_w4, target);
        }
    }
}

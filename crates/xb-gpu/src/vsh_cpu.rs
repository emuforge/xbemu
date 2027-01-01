//! NV2A vertex shader microcode disassembler and CPU emulator.
//!
//! Decodes 128-bit NV2A transform program instructions (four `u32` words per
//! slot) into structured [`Step`] operations (paired MAC and ILU units) and
//! executes vertex programs and vertex state shaders on the CPU.
//!
//! Hardware behaviors preserved from the reference implementation:
//! - Finite-times-finite overflow clamps to the largest finite `f32` of the
//!   same sign in multiply and dot-product instructions.
//! - `SLT` and `SGE` treat `-0.0` as less than `+0.0`.
//! - `ARL` adds a `+1/16384` bias before `floor` so whole-number bone indices
//!   computed in floating point do not round down by one (Ed, Edd n Eddy).
//! - Paired MAC and ILU operations read all inputs before either unit writes
//!   back, then MAC writes before ILU. A paired ILU write to a temporary
//!   register always targets `r1`.
//! - Reading temporary register `r12` aliases output register `o0` (`oPos`).

use std::fmt;

/// Maximum number of instruction slots in an NV2A transform program.
pub const MAX_TRANSFORM_PROGRAM_LENGTH: usize = 136;

/// Number of vertex attribute input registers (`v0`..`v15`).
pub const INPUT_REG_COUNT: usize = 16;

/// Number of vertex output registers (`o0`..`o12`; slots 1 and 2 are unused).
pub const OUTPUT_REG_COUNT: usize = 13;

/// Number of general-purpose temporary registers (`r0`..`r11`).
pub const TEMP_REG_COUNT: usize = 12;

/// Number of program constant / context registers (`c0`..`c191`).
pub const CONTEXT_REG_COUNT: usize = 192;

/// Unified opcode for NV2A MAC and ILU operations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Opcode {
    /// No operation.
    #[default]
    Nop,
    /// Copy vector (`MOV`).
    Mov,
    /// Component-wise multiply (`MUL`).
    Mul,
    /// Component-wise add (`ADD`).
    Add,
    /// Component-wise multiply-add (`MAD`).
    Mad,
    /// 3-component dot product, broadcast to all lanes (`DP3`).
    Dp3,
    /// Homogeneous dot product `a.xyz . b.xyz + b.w`, broadcast (`DPH`).
    Dph,
    /// 4-component dot product, broadcast to all lanes (`DP4`).
    Dp4,
    /// Distance vector `[1, a.y * b.y, a.z, b.w]` (`DST`).
    Dst,
    /// Component-wise minimum (`MIN`).
    Min,
    /// Component-wise maximum (`MAX`).
    Max,
    /// Set if less than (`SLT`).
    Slt,
    /// Set if greater than or equal (`SGE`).
    Sge,
    /// Address register load (`ARL`).
    Arl,
    /// Reciprocal `1 / x`, broadcast (`RCP`).
    Rcp,
    /// Clamped reciprocal, broadcast (`RCC`).
    Rcc,
    /// Reciprocal square root `1 / sqrt(|x|)`, broadcast (`RSQ`).
    Rsq,
    /// Base-2 exponential approximation (`EXP`).
    Exp,
    /// Base-2 logarithm approximation (`LOG`).
    Log,
    /// Lighting coefficients (`LIT`).
    Lit,
}

/// Vector lane selector for input operand swizzling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Swizzle {
    /// X component (lane 0).
    #[default]
    X = 0,
    /// Y component (lane 1).
    Y = 1,
    /// Z component (lane 2).
    Z = 2,
    /// W component (lane 3).
    W = 3,
}

impl Swizzle {
    /// Decodes a 2-bit swizzle lane selector.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 0x3 {
            0 => Self::X,
            1 => Self::Y,
            2 => Self::Z,
            _ => Self::W,
        }
    }

    /// Returns the lane index (`0..=3`).
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// 4-bit destination component write mask (bit 3 = X, bit 2 = Y, bit 1 = Z,
/// bit 0 = W).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Writemask(u8);

impl Writemask {
    /// Empty mask (no components selected).
    pub const NONE: Self = Self(0x0);
    /// W component only.
    pub const W: Self = Self(0x1);
    /// Z component only.
    pub const Z: Self = Self(0x2);
    /// Z and W components.
    pub const ZW: Self = Self(0x3);
    /// Y component only.
    pub const Y: Self = Self(0x4);
    /// Y and W components.
    pub const YW: Self = Self(0x5);
    /// Y and Z components.
    pub const YZ: Self = Self(0x6);
    /// Y, Z, and W components.
    pub const YZW: Self = Self(0x7);
    /// X component only.
    pub const X: Self = Self(0x8);
    /// X and W components.
    pub const XW: Self = Self(0x9);
    /// X and Z components.
    pub const XZ: Self = Self(0xA);
    /// X, Z, and W components.
    pub const XZW: Self = Self(0xB);
    /// X and Y components.
    pub const XY: Self = Self(0xC);
    /// X, Y, and W components.
    pub const XYW: Self = Self(0xD);
    /// X, Y, and Z components.
    pub const XYZ: Self = Self(0xE);
    /// All four components (`XYZW`).
    pub const XYZW: Self = Self(0xF);

    /// Creates a writemask from the low 4 bits of `bits`.
    #[must_use]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits & 0xF)
    }

    /// Returns the raw 4-bit mask value.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Returns `true` when no lanes are selected.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` when the X lane is enabled.
    #[must_use]
    pub const fn has_x(self) -> bool {
        (self.0 & Self::X.0) != 0
    }

    /// Returns `true` when the Y lane is enabled.
    #[must_use]
    pub const fn has_y(self) -> bool {
        (self.0 & Self::Y.0) != 0
    }

    /// Returns `true` when the Z lane is enabled.
    #[must_use]
    pub const fn has_z(self) -> bool {
        (self.0 & Self::Z.0) != 0
    }

    /// Returns `true` when the W lane is enabled.
    #[must_use]
    pub const fn has_w(self) -> bool {
        (self.0 & Self::W.0) != 0
    }
}

/// Register bank referenced by an instruction operand or destination.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RegisterType {
    /// Unused operand or output slot.
    #[default]
    None,
    /// Temporary register (`r0`..`r11`, or `r12` reading `oPos`).
    Temporary,
    /// Vertex attribute input register (`v0`..`v15`).
    Input,
    /// Vertex output register (`o0`..`o12`).
    Output,
    /// Program constant / context register (`c0`..`c191`).
    Context,
    /// Address register (`a0`).
    Address,
}

/// Named NV2A vertex shader output register indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum OutputRegister {
    /// Homogeneous clip-space position (`oPos`, `o0`).
    Pos = 0,
    /// Front-facing diffuse color (`oD0`, `o3`).
    Diffuse = 3,
    /// Front-facing specular color (`oD1`, `o4`).
    Specular = 4,
    /// Fog coordinate (`oFog`, `o5`).
    FogCoord = 5,
    /// Point sprite size (`oPts`, `o6`).
    PointSize = 6,
    /// Back-facing diffuse color (`oB0`, `o7`).
    BackDiffuse = 7,
    /// Back-facing specular color (`oB1`, `o8`).
    BackSpecular = 8,
    /// Texture coordinate set 0 (`oT0`, `o9`).
    Tex0 = 9,
    /// Texture coordinate set 1 (`oT1`, `o10`).
    Tex1 = 10,
    /// Texture coordinate set 2 (`oT2`, `o11`).
    Tex2 = 11,
    /// Texture coordinate set 3 (`oT3`, `o12`).
    Tex3 = 12,
}

impl OutputRegister {
    /// Returns the index into [`ExecutionState::output_regs`].
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Converts a raw output register index into a named output register, if
    /// valid.
    #[must_use]
    pub const fn from_index(index: u32) -> Option<Self> {
        match index {
            0 => Some(Self::Pos),
            3 => Some(Self::Diffuse),
            4 => Some(Self::Specular),
            5 => Some(Self::FogCoord),
            6 => Some(Self::PointSize),
            7 => Some(Self::BackDiffuse),
            8 => Some(Self::BackSpecular),
            9 => Some(Self::Tex0),
            10 => Some(Self::Tex1),
            11 => Some(Self::Tex2),
            12 => Some(Self::Tex3),
            _ => None,
        }
    }
}

/// Destination register descriptor for an NV2A shader operation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Output {
    /// Target register bank.
    pub reg_type: RegisterType,
    /// Register index within `reg_type`.
    pub index: u32,
    /// Component write mask.
    pub writemask: Writemask,
}

/// Source operand descriptor for an NV2A shader operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Input {
    /// Source register bank.
    pub reg_type: RegisterType,
    /// Base register index within `reg_type`.
    pub index: u32,
    /// Per-lane swizzle (`[x, y, z, w]`).
    pub swizzle: [Swizzle; 4],
    /// Whether the fetched operand is negated.
    pub is_negated: bool,
    /// Whether a context register index is offset by `a0.x`.
    pub is_relative: bool,
}

impl Default for Input {
    fn default() -> Self {
        Self {
            reg_type: RegisterType::None,
            index: 0,
            swizzle: [Swizzle::X, Swizzle::Y, Swizzle::Z, Swizzle::W],
            is_negated: false,
            is_relative: false,
        }
    }
}

/// Single MAC or ILU operation within a decoded shader step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Operation {
    /// Operation opcode (`Opcode::Nop` when the unit is idle).
    pub opcode: Opcode,
    /// Up to two output destinations (e.g. a temporary and an output/context).
    pub outputs: [Output; 2],
    /// Up to three source inputs.
    pub inputs: [Input; 3],
}

/// Decoded 128-bit NV2A vertex shader instruction slot (paired MAC + ILU).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Step {
    /// Vector multiply-accumulate unit operation.
    pub mac: Operation,
    /// Scalar inverse-logic unit operation.
    pub ilu: Operation,
    /// Marks the final instruction of the program.
    pub is_final: bool,
}

/// Decoded NV2A vertex shader or vertex state program.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Program {
    /// Decoded instruction slots in program order.
    pub steps: Vec<Step>,
}

impl Program {
    /// Returns the decoded instruction steps.
    #[must_use]
    pub fn steps(&self) -> &[Step] {
        &self.steps
    }
}

/// Error returned while disassembling an NV2A microcode instruction or program.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParseError {
    /// Program slot count is zero or exceeds [`MAX_TRANSFORM_PROGRAM_LENGTH`],
    /// or a flat word slice is not a multiple of 4 words.
    BadProgramSize,
    /// `ARL` was encoded alongside a conflicting MAC output destination.
    ArlConflict,
    /// Unrecognized 4-bit MAC opcode encoding.
    BadMacOpcode(u32),
    /// Unrecognized 3-bit ILU opcode encoding.
    BadIluOpcode(u32),
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadProgramSize => f.write_str("invalid NV2A vertex shader program length"),
            Self::ArlConflict => f.write_str("ARL instruction has a conflicting MAC output"),
            Self::BadMacOpcode(op) => write!(f, "unknown NV2A MAC opcode {op}"),
            Self::BadIluOpcode(op) => write!(f, "unknown NV2A ILU opcode {op}"),
        }
    }
}

impl std::error::Error for ParseError {}

/// Full register file state for CPU execution of an NV2A vertex program.
///
/// Each register holds a 4-component `f32` vector `[x, y, z, w]`.
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutionState {
    /// Vertex attribute input registers `v0`..`v15`.
    pub input_regs: [[f32; 4]; INPUT_REG_COUNT],
    /// Vertex output registers `o0`..`o12` (slots 1 and 2 are never written).
    pub output_regs: [[f32; 4]; OUTPUT_REG_COUNT],
    /// General-purpose temporary registers `r0`..`r11`.
    pub temp_regs: [[f32; 4]; TEMP_REG_COUNT],
    /// Program constant / context registers `c0`..`c191`.
    pub context_regs: [[f32; 4]; CONTEXT_REG_COUNT],
    /// Address register `a0`.
    pub address_reg: [f32; 4],
}

impl Default for ExecutionState {
    fn default() -> Self {
        Self::new()
    }
}

impl ExecutionState {
    /// Creates a zero-initialized execution state.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            input_regs: [[0.0; 4]; INPUT_REG_COUNT],
            output_regs: [[0.0; 4]; OUTPUT_REG_COUNT],
            temp_regs: [[0.0; 4]; TEMP_REG_COUNT],
            context_regs: [[0.0; 4]; CONTEXT_REG_COUNT],
            address_reg: [0.0; 4],
        }
    }

    /// Creates a zero-initialized execution state seeded with `context_regs`.
    #[must_use]
    pub const fn with_context(context_regs: [[f32; 4]; CONTEXT_REG_COUNT]) -> Self {
        Self {
            input_regs: [[0.0; 4]; INPUT_REG_COUNT],
            output_regs: [[0.0; 4]; OUTPUT_REG_COUNT],
            temp_regs: [[0.0; 4]; TEMP_REG_COUNT],
            context_regs,
            address_reg: [0.0; 4],
        }
    }

    /// Clears all register banks to zero.
    pub fn reset(&mut self) {
        self.input_regs = [[0.0; 4]; INPUT_REG_COUNT];
        self.output_regs = [[0.0; 4]; OUTPUT_REG_COUNT];
        self.temp_regs = [[0.0; 4]; TEMP_REG_COUNT];
        self.context_regs = [[0.0; 4]; CONTEXT_REG_COUNT];
        self.address_reg = [0.0; 4];
    }

    /// Reads a named vertex output register.
    #[must_use]
    pub const fn output(&self, reg: OutputRegister) -> [f32; 4] {
        self.output_regs[reg.index()]
    }
}

// ---- Microcode disassembler ----

const INPUT_TYPE_TABLE: [RegisterType; 4] =
    [RegisterType::None, RegisterType::Temporary, RegisterType::Input, RegisterType::Context];

const ILU_OPCODE_TABLE: [Opcode; 8] = [
    Opcode::Nop,
    Opcode::Mov,
    Opcode::Rcp,
    Opcode::Rcc,
    Opcode::Rsq,
    Opcode::Exp,
    Opcode::Log,
    Opcode::Lit,
];

const MAC_OPCODE_TABLE: [Opcode; 14] = [
    Opcode::Nop,
    Opcode::Mov,
    Opcode::Mul,
    Opcode::Add,
    Opcode::Mad,
    Opcode::Dp3,
    Opcode::Dph,
    Opcode::Dp4,
    Opcode::Dst,
    Opcode::Min,
    Opcode::Max,
    Opcode::Slt,
    Opcode::Sge,
    Opcode::Arl,
];

#[inline]
const fn extract(token: &[u32; 4], word: usize, start: u32, size: u32) -> u32 {
    (token[word] >> start) & ((1u32 << size) - 1)
}

#[inline]
const fn parse_a_swizzle(token: &[u32; 4]) -> [Swizzle; 4] {
    [
        Swizzle::from_bits(extract(token, 1, 6, 2)),
        Swizzle::from_bits(extract(token, 1, 4, 2)),
        Swizzle::from_bits(extract(token, 1, 2, 2)),
        Swizzle::from_bits(extract(token, 1, 0, 2)),
    ]
}

#[inline]
const fn parse_b_swizzle(token: &[u32; 4]) -> [Swizzle; 4] {
    [
        Swizzle::from_bits(extract(token, 2, 23, 2)),
        Swizzle::from_bits(extract(token, 2, 21, 2)),
        Swizzle::from_bits(extract(token, 2, 19, 2)),
        Swizzle::from_bits(extract(token, 2, 17, 2)),
    ]
}

#[inline]
const fn parse_c_swizzle(token: &[u32; 4]) -> [Swizzle; 4] {
    [
        Swizzle::from_bits(extract(token, 2, 8, 2)),
        Swizzle::from_bits(extract(token, 2, 6, 2)),
        Swizzle::from_bits(extract(token, 2, 4, 2)),
        Swizzle::from_bits(extract(token, 2, 2, 2)),
    ]
}

#[inline]
const fn parse_c_temp_reg(token: &[u32; 4]) -> u32 {
    let low = extract(token, 3, 30, 2);
    let high = extract(token, 2, 0, 2);
    ((high & 0x03) << 2) | (low & 0x03)
}

#[inline]
fn decode_input(
    reg_type: RegisterType,
    token: &[u32; 4],
    negate: bool,
    temp_reg: u32,
    swizzle: [Swizzle; 4],
) -> Input {
    let mut input = Input { reg_type, ..Input::default() };
    match reg_type {
        RegisterType::Temporary => input.index = temp_reg,
        RegisterType::Input => input.index = extract(token, 1, 9, 4),
        RegisterType::Context => {
            input.index = extract(token, 1, 13, 8);
            input.is_relative = extract(token, 3, 1, 1) != 0;
        }
        _ => return input,
    }
    input.is_negated = negate;
    input.swizzle = swizzle;
    input
}

fn parse_inputs(token: &[u32; 4]) -> [Input; 3] {
    let a_type = INPUT_TYPE_TABLE[extract(token, 2, 26, 2) as usize];
    let b_type = INPUT_TYPE_TABLE[extract(token, 2, 11, 2) as usize];
    let c_type = INPUT_TYPE_TABLE[extract(token, 3, 28, 2) as usize];

    let a = decode_input(
        a_type,
        token,
        extract(token, 1, 8, 1) != 0,
        extract(token, 2, 28, 4),
        parse_a_swizzle(token),
    );
    let b = decode_input(
        b_type,
        token,
        extract(token, 2, 25, 1) != 0,
        extract(token, 2, 13, 4),
        parse_b_swizzle(token),
    );
    let c = decode_input(
        c_type,
        token,
        extract(token, 2, 10, 1) != 0,
        parse_c_temp_reg(token),
        parse_c_swizzle(token),
    );
    [a, b, c]
}

fn parse_outputs(step: &mut Step, token: &[u32; 4]) -> Result<(), ParseError> {
    let out_temp_register = extract(token, 3, 20, 4);
    let temp_writemask_mac = Writemask::from_bits(extract(token, 3, 24, 4) as u8);
    let temp_writemask_ilu = Writemask::from_bits(extract(token, 3, 16, 4) as u8);

    if !temp_writemask_mac.is_empty() {
        step.mac.outputs[0] = Output {
            reg_type: RegisterType::Temporary,
            index: out_temp_register,
            writemask: temp_writemask_mac,
        };
    }

    if !temp_writemask_ilu.is_empty() {
        // Paired ILU instructions that write to temporary registers always
        // target r1 on NV2A hardware.
        let index = if step.mac.opcode != Opcode::Nop { 1 } else { out_temp_register };
        step.ilu.outputs[0] =
            Output { reg_type: RegisterType::Temporary, index, writemask: temp_writemask_ilu };
    }

    let output_writemask = Writemask::from_bits(extract(token, 3, 12, 4) as u8);
    if !output_writemask.is_empty() {
        let outputs = if extract(token, 3, 2, 1) != 0 {
            &mut step.ilu.outputs
        } else {
            &mut step.mac.outputs
        };
        let slot = if outputs[0].reg_type == RegisterType::None { 0 } else { 1 };
        let reg_type = if extract(token, 3, 11, 1) != 0 {
            RegisterType::Output
        } else {
            RegisterType::Context
        };
        outputs[slot] =
            Output { reg_type, index: extract(token, 3, 3, 8), writemask: output_writemask };
    }

    if step.mac.opcode == Opcode::Arl {
        if step.mac.outputs[0].reg_type != RegisterType::None {
            return Err(ParseError::ArlConflict);
        }
        step.mac.outputs[0] =
            Output { reg_type: RegisterType::Address, index: 0, writemask: Writemask::NONE };
    }

    Ok(())
}

/// Disassembles a single 128-bit NV2A transform instruction token into a
/// [`Step`].
///
/// # Errors
///
/// Returns [`ParseError::BadMacOpcode`], [`ParseError::BadIluOpcode`], or
/// [`ParseError::ArlConflict`] when the instruction encoding is invalid.
pub fn parse_step(token: &[u32; 4]) -> Result<Step, ParseError> {
    let mac_raw = extract(token, 1, 21, 4);
    let ilu_raw = extract(token, 1, 25, 3);

    let mac_opcode =
        *MAC_OPCODE_TABLE.get(mac_raw as usize).ok_or(ParseError::BadMacOpcode(mac_raw))?;
    let ilu_opcode =
        *ILU_OPCODE_TABLE.get(ilu_raw as usize).ok_or(ParseError::BadIluOpcode(ilu_raw))?;

    let mut step = Step {
        mac: Operation { opcode: mac_opcode, ..Operation::default() },
        ilu: Operation { opcode: ilu_opcode, ..Operation::default() },
        is_final: extract(token, 3, 0, 1) != 0,
    };

    if step.mac.opcode == Opcode::Nop && step.ilu.opcode == Opcode::Nop {
        return Ok(step);
    }

    parse_outputs(&mut step, token)?;

    let inputs = parse_inputs(token);

    match step.mac.opcode {
        Opcode::Nop => {}
        Opcode::Mov | Opcode::Arl => {
            step.mac.inputs[0] = inputs[0];
        }
        Opcode::Mul
        | Opcode::Dp3
        | Opcode::Dp4
        | Opcode::Dph
        | Opcode::Dst
        | Opcode::Min
        | Opcode::Max
        | Opcode::Sge
        | Opcode::Slt => {
            step.mac.inputs[0] = inputs[0];
            step.mac.inputs[1] = inputs[1];
        }
        Opcode::Mad => {
            step.mac.inputs[0] = inputs[0];
            step.mac.inputs[1] = inputs[1];
            step.mac.inputs[2] = inputs[2];
        }
        Opcode::Add => {
            step.mac.inputs[0] = inputs[0];
            step.mac.inputs[1] = inputs[2];
        }
        _ => return Err(ParseError::BadMacOpcode(mac_raw)),
    }

    match step.ilu.opcode {
        Opcode::Nop => {}
        Opcode::Mov | Opcode::Lit => {
            step.ilu.inputs[0] = inputs[2];
        }
        Opcode::Rcp | Opcode::Rcc | Opcode::Rsq | Opcode::Exp | Opcode::Log => {
            let mut input = inputs[2];
            input.swizzle = [input.swizzle[0]; 4];
            step.ilu.inputs[0] = input;
        }
        _ => return Err(ParseError::BadIluOpcode(ilu_raw)),
    }

    Ok(step)
}

/// Disassembles a slice of 128-bit NV2A transform program slots into a
/// [`Program`].
///
/// # Errors
///
/// Returns [`ParseError::BadProgramSize`] if `tokens` is empty or exceeds
/// [`MAX_TRANSFORM_PROGRAM_LENGTH`], or propagates any [`parse_step`] error.
pub fn parse_program(tokens: &[[u32; 4]]) -> Result<Program, ParseError> {
    if tokens.is_empty() || tokens.len() > MAX_TRANSFORM_PROGRAM_LENGTH {
        return Err(ParseError::BadProgramSize);
    }

    let mut steps = Vec::with_capacity(tokens.len());
    for token in tokens {
        steps.push(parse_step(token)?);
    }
    Ok(Program { steps })
}

/// Disassembles a flat `u32` word slice (4 words per instruction slot) into a
/// [`Program`].
///
/// # Errors
///
/// Returns [`ParseError::BadProgramSize`] if `words.len()` is not a non-zero
/// multiple of 4 within [`MAX_TRANSFORM_PROGRAM_LENGTH`] slots, or propagates
/// any [`parse_step`] error.
pub fn parse_program_words(words: &[u32]) -> Result<Program, ParseError> {
    let (chunks, remainder) = words.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(ParseError::BadProgramSize);
    }
    parse_program(chunks)
}

// ---- Scalar / vector ALU operations ----

// NV2A does not allow multiplication of two finite numbers to produce infinity;
// it clamps the result to the largest finite f32 with the same sign.
#[inline]
fn fix_inf_mult(a: f32, b: f32) -> f32 {
    let output = a * b;
    if !output.is_infinite() || a.is_infinite() || b.is_infinite() {
        return output;
    }
    let fixed = (output.to_bits() & 0xFF00_0000) + 0x007F_FFFF;
    f32::from_bits(fixed)
}

#[inline]
fn fix_inf(v: f32) -> f32 {
    if !v.is_infinite() {
        return v;
    }
    let fixed = (v.to_bits() & 0xFF00_0000) + 0x007F_FFFF;
    f32::from_bits(fixed)
}

#[inline]
fn nv2a_less_than(a: f32, b: f32) -> f32 {
    if a < b {
        return 1.0;
    }
    // NV2A hardware treats -0.0 as strictly less than +0.0.
    if a.to_bits() == 0x8000_0000 && b.to_bits() == 0 {
        return 1.0;
    }
    0.0
}

/// Executes NV2A `MOV`: copies `a` unchanged.
#[inline]
#[must_use]
pub fn op_mov(a: [f32; 4]) -> [f32; 4] {
    a
}

/// Executes NV2A `ARL`: floors `a.x + 1/16384` and replicates to all lanes.
#[inline]
#[must_use]
pub fn op_arl(a: [f32; 4]) -> [f32; 4] {
    let val = (a[0] + (1.0 / 16384.0)).floor();
    [val; 4]
}

/// Executes NV2A `MUL`: component-wise multiply with finite-overflow clamping.
#[inline]
#[must_use]
pub fn op_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        fix_inf_mult(a[0], b[0]),
        fix_inf_mult(a[1], b[1]),
        fix_inf_mult(a[2], b[2]),
        fix_inf_mult(a[3], b[3]),
    ]
}

/// Executes NV2A `ADD`: component-wise addition.
#[inline]
#[must_use]
pub fn op_add(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

/// Executes NV2A `MAD`: component-wise multiply-add with finite-overflow
/// clamping on the product.
#[inline]
#[must_use]
pub fn op_mad(a: [f32; 4], b: [f32; 4], c: [f32; 4]) -> [f32; 4] {
    [
        fix_inf_mult(a[0], b[0]) + c[0],
        fix_inf_mult(a[1], b[1]) + c[1],
        fix_inf_mult(a[2], b[2]) + c[2],
        fix_inf_mult(a[3], b[3]) + c[3],
    ]
}

/// Executes NV2A `DP3`: 3-component dot product, clamped against infinity and
/// broadcast to all lanes.
#[inline]
#[must_use]
pub fn op_dp3(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let result =
        fix_inf(fix_inf_mult(a[0], b[0]) + fix_inf_mult(a[1], b[1]) + fix_inf_mult(a[2], b[2]));
    [result; 4]
}

/// Executes NV2A `DPH`: homogeneous dot product `a.xyz . b.xyz + b.w`, clamped
/// against infinity and broadcast to all lanes.
#[inline]
#[must_use]
pub fn op_dph(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let result = fix_inf(
        fix_inf_mult(a[0], b[0]) + fix_inf_mult(a[1], b[1]) + fix_inf_mult(a[2], b[2]) + b[3],
    );
    [result; 4]
}

/// Executes NV2A `DP4`: 4-component dot product, clamped against infinity and
/// broadcast to all lanes.
#[inline]
#[must_use]
pub fn op_dp4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let result = fix_inf(
        fix_inf_mult(a[0], b[0])
            + fix_inf_mult(a[1], b[1])
            + fix_inf_mult(a[2], b[2])
            + fix_inf_mult(a[3], b[3]),
    );
    [result; 4]
}

/// Executes NV2A `DST`: distance vector `[1.0, a.y * b.y, a.z, b.w]`.
#[inline]
#[must_use]
pub fn op_dst(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [1.0, fix_inf_mult(a[1], b[1]), a[2], b[3]]
}

/// Executes NV2A `MIN`: component-wise minimum (`a < b ? a : b`).
#[inline]
#[must_use]
pub fn op_min(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        if a[0] < b[0] { a[0] } else { b[0] },
        if a[1] < b[1] { a[1] } else { b[1] },
        if a[2] < b[2] { a[2] } else { b[2] },
        if a[3] < b[3] { a[3] } else { b[3] },
    ]
}

/// Executes NV2A `MAX`: component-wise maximum (`a > b ? a : b`).
#[inline]
#[must_use]
pub fn op_max(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        if a[0] > b[0] { a[0] } else { b[0] },
        if a[1] > b[1] { a[1] } else { b[1] },
        if a[2] > b[2] { a[2] } else { b[2] },
        if a[3] > b[3] { a[3] } else { b[3] },
    ]
}

/// Executes NV2A `SLT`: component-wise set-if-less-than (`-0.0 < +0.0`).
#[inline]
#[must_use]
pub fn op_slt(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        nv2a_less_than(a[0], b[0]),
        nv2a_less_than(a[1], b[1]),
        nv2a_less_than(a[2], b[2]),
        nv2a_less_than(a[3], b[3]),
    ]
}

/// Executes NV2A `SGE`: component-wise set-if-greater-or-equal (`1.0 - SLT`).
#[inline]
#[must_use]
pub fn op_sge(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        1.0 - nv2a_less_than(a[0], b[0]),
        1.0 - nv2a_less_than(a[1], b[1]),
        1.0 - nv2a_less_than(a[2], b[2]),
        1.0 - nv2a_less_than(a[3], b[3]),
    ]
}

/// Executes NV2A `RCP`: reciprocal of `a.x` preserving zero sign, broadcast.
#[inline]
#[must_use]
pub fn op_rcp(a: [f32; 4]) -> [f32; 4] {
    let x = a[0];
    let result = if x == 1.0 {
        1.0
    } else if x == 0.0 {
        if (x.to_bits() & 0x8000_0000) != 0 { f32::NEG_INFINITY } else { f32::INFINITY }
    } else {
        1.0 / x
    };
    [result; 4]
}

/// Executes NV2A `RCC`: clamped reciprocal of `a.x`, broadcast.
#[inline]
#[must_use]
pub fn op_rcc(a: [f32; 4]) -> [f32; 4] {
    const RCC_MAX_BITS: u32 = 0x5F80_0000;
    const RCC_MAX_NEG_BITS: u32 = 0xDF80_0000;

    let x = a[0];
    let result = if x == 1.0 {
        1.0
    } else {
        let mut r = 1.0 / x;
        if r > 0.0 {
            if r < 5.421_01e-20 {
                r = 5.421_01e-20;
            } else if r > 1.884_467e19 {
                r = f32::from_bits(RCC_MAX_BITS);
            }
        } else if r < -1.884_467e19 {
            r = f32::from_bits(RCC_MAX_NEG_BITS);
        } else if r > -5.421_01e-20 {
            r = -5.421_01e-20;
        }
        r
    };
    [result; 4]
}

/// Executes NV2A `RSQ`: reciprocal square root of `|a.x|`, broadcast.
#[inline]
#[must_use]
pub fn op_rsq(a: [f32; 4]) -> [f32; 4] {
    let x = a[0].abs();
    let result = if x == 1.0 {
        1.0
    } else if x == 0.0 {
        f32::INFINITY
    } else {
        1.0 / x.sqrt()
    };
    [result; 4]
}

/// Executes NV2A `EXP`: `[2^floor(x), x - floor(x), 2^x, 1.0]`.
#[inline]
#[must_use]
pub fn op_exp(a: [f32; 4]) -> [f32; 4] {
    let x = a[0];
    let tmp = x.floor();
    [2.0_f32.powf(tmp), x - tmp, 2.0_f32.powf(x), 1.0]
}

/// Executes NV2A `LOG`: `[floor(log2(|x|)), mantissa(|x|) in [1, 2), log2(|x|), 1.0]`.
#[inline]
#[must_use]
pub fn op_log(a: [f32; 4]) -> [f32; 4] {
    let tmp = a[0].abs();
    if tmp == 0.0 {
        [f32::NEG_INFINITY, 1.0, f32::NEG_INFINITY, 1.0]
    } else if tmp.is_infinite() {
        [f32::INFINITY, 1.0, f32::INFINITY, 1.0]
    } else {
        let bits = tmp.to_bits();
        let exponent = ((bits >> 23) & 0xFF) as i32 - 127;
        let mantissa = (bits & 0x007F_FFFF) | 0x3F80_0000;
        [exponent as f32, f32::from_bits(mantissa), tmp.log2(), 1.0]
    }
}

/// Executes NV2A `LIT`: lighting coefficients from `[N.L, N.H, _, power]`.
#[inline]
#[must_use]
pub fn op_lit(a: [f32; 4]) -> [f32; 4] {
    const MAX_POWER: f32 = 127.9961;

    let mut out = [1.0, 0.0, 0.0, 1.0];
    let power = a[3].clamp(-MAX_POWER, MAX_POWER);
    if a[0] > 0.0 {
        out[1] = a[0];
        if a[1] > 0.0 {
            out[2] = a[1].powf(power);
        }
    }
    out
}

fn dispatch_op(opcode: Opcode, inputs: &[[f32; 4]; 3]) -> [f32; 4] {
    match opcode {
        Opcode::Nop => [0.0; 4],
        Opcode::Mov => op_mov(inputs[0]),
        Opcode::Mul => op_mul(inputs[0], inputs[1]),
        Opcode::Add => op_add(inputs[0], inputs[1]),
        Opcode::Mad => op_mad(inputs[0], inputs[1], inputs[2]),
        Opcode::Dp3 => op_dp3(inputs[0], inputs[1]),
        Opcode::Dph => op_dph(inputs[0], inputs[1]),
        Opcode::Dp4 => op_dp4(inputs[0], inputs[1]),
        Opcode::Dst => op_dst(inputs[0], inputs[1]),
        Opcode::Min => op_min(inputs[0], inputs[1]),
        Opcode::Max => op_max(inputs[0], inputs[1]),
        Opcode::Slt => op_slt(inputs[0], inputs[1]),
        Opcode::Sge => op_sge(inputs[0], inputs[1]),
        Opcode::Arl => op_arl(inputs[0]),
        Opcode::Rcp => op_rcp(inputs[0]),
        Opcode::Rcc => op_rcc(inputs[0]),
        Opcode::Rsq => op_rsq(inputs[0]),
        Opcode::Exp => op_exp(inputs[0]),
        Opcode::Log => op_log(inputs[0]),
        Opcode::Lit => op_lit(inputs[0]),
    }
}

// ---- Program and step emulator ----

#[inline]
fn swizzle_and_negate(src: [f32; 4], swizzle: [Swizzle; 4], negate: bool) -> [f32; 4] {
    let mult = if negate { -1.0 } else { 1.0 };
    [
        mult * src[swizzle[0].index()],
        mult * src[swizzle[1].index()],
        mult * src[swizzle[2].index()],
        mult * src[swizzle[3].index()],
    ]
}

#[inline]
fn fetch_value(state: &ExecutionState, input: &Input) -> [f32; 4] {
    let raw = match input.reg_type {
        RegisterType::Temporary => {
            if input.index == 12 {
                state.output_regs[0]
            } else {
                state.temp_regs.get(input.index as usize).copied().unwrap_or([0.0; 4])
            }
        }
        RegisterType::Input => {
            state.input_regs.get(input.index as usize).copied().unwrap_or([0.0; 4])
        }
        RegisterType::Context => {
            let base = input.index as i32;
            let offset = if input.is_relative {
                // Match GPU constant indexing: clamp c[A0 + ix] to 0..=191 (NBA Jam).
                let a0 = state.address_reg[0].clamp(-256.0, 256.0) as i32;
                (base + a0).clamp(0, (CONTEXT_REG_COUNT - 1) as i32)
            } else {
                base
            };
            if offset >= 0 {
                state.context_regs.get(offset as usize).copied().unwrap_or([0.0; 4])
            } else {
                [0.0; 4]
            }
        }
        RegisterType::None | RegisterType::Output | RegisterType::Address => [0.0; 4],
    };
    swizzle_and_negate(raw, input.swizzle, input.is_negated)
}

#[inline]
fn write_masked(dst: &mut [f32; 4], result: [f32; 4], writemask: Writemask) {
    if writemask.has_x() {
        dst[0] = result[0];
    }
    if writemask.has_y() {
        dst[1] = result[1];
    }
    if writemask.has_z() {
        dst[2] = result[2];
    }
    if writemask.has_w() {
        dst[3] = result[3];
    }
}

fn apply_operation(
    state: &mut ExecutionState,
    op: &Operation,
    inputs: &[[f32; 4]; 3],
    mut context_dirty: Option<&mut [bool; CONTEXT_REG_COUNT]>,
) {
    if op.opcode == Opcode::Nop {
        return;
    }

    let result = dispatch_op(op.opcode, inputs);

    for out in &op.outputs {
        match out.reg_type {
            RegisterType::None | RegisterType::Input => continue,
            RegisterType::Output => {
                if let Some(reg) = state.output_regs.get_mut(out.index as usize) {
                    write_masked(reg, result, out.writemask);
                }
            }
            RegisterType::Temporary => {
                if let Some(reg) = state.temp_regs.get_mut(out.index as usize) {
                    write_masked(reg, result, out.writemask);
                }
            }
            RegisterType::Context => {
                let idx = out.index as usize;
                if let Some(reg) = state.context_regs.get_mut(idx) {
                    write_masked(reg, result, out.writemask);
                    if let Some(dirty) = context_dirty.as_deref_mut() {
                        dirty[idx] = true;
                    }
                }
            }
            RegisterType::Address => {
                // `ARL` decodes with an empty writemask because NV2A microcode
                // has no mask bits for `a0`; update all lanes (which all carry
                // the floored scalar) unless a caller explicitly sets a mask.
                if out.writemask.is_empty() {
                    state.address_reg = result;
                } else {
                    write_masked(&mut state.address_reg, result, out.writemask);
                }
            }
        }
    }
}

fn prepare_inputs(state: &ExecutionState, step: &Step) -> ([[f32; 4]; 3], [f32; 4]) {
    let mut mac_inputs = [[0.0; 4]; 3];
    let mut ilu_input = [0.0; 4];

    if step.mac.opcode != Opcode::Nop {
        for (slot, input) in mac_inputs.iter_mut().zip(step.mac.inputs.iter()) {
            if input.reg_type == RegisterType::None {
                break;
            }
            *slot = fetch_value(state, input);
        }
    }
    if step.ilu.opcode != Opcode::Nop {
        ilu_input = fetch_value(state, &step.ilu.inputs[0]);
    }
    (mac_inputs, ilu_input)
}

fn apply_step_inner(
    state: &mut ExecutionState,
    step: &Step,
    mut context_dirty: Option<&mut [bool; CONTEXT_REG_COUNT]>,
) {
    // Snapshot all inputs for both units before either writes back so paired
    // MAC and ILU instructions never observe each other's outputs in the same
    // step.
    let (mac_inputs, ilu_input) = prepare_inputs(state, step);

    if step.mac.opcode != Opcode::Nop {
        apply_operation(state, &step.mac, &mac_inputs, context_dirty.as_deref_mut());
    }
    if step.ilu.opcode != Opcode::Nop {
        let ilu_inputs = [ilu_input, [0.0; 4], [0.0; 4]];
        apply_operation(state, &step.ilu, &ilu_inputs, context_dirty);
    }
}

/// Emulates a single decoded [`Step`] against `state`.
pub fn apply_step(state: &mut ExecutionState, step: &Step) {
    apply_step_inner(state, step, None);
}

/// Emulates `program` against `state`, stopping after the first step with
/// [`Step::is_final`] set (or when `program.steps` ends).
pub fn execute(state: &mut ExecutionState, program: &Program) {
    for step in &program.steps {
        apply_step_inner(state, step, None);
        if step.is_final {
            break;
        }
    }
}

/// Emulates `program` against `state` and sets `context_dirty[i] = true` for
/// every context register `c[i]` written by the program.
///
/// Existing `true` entries in `context_dirty` are preserved.
pub fn execute_track_context_writes(
    state: &mut ExecutionState,
    program: &Program,
    context_dirty: &mut [bool; CONTEXT_REG_COUNT],
) {
    for step in &program.steps {
        apply_step_inner(state, step, Some(context_dirty));
        if step.is_final {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_vec_close(actual: [f32; 4], expected: [f32; 4], eps: f32) {
        for i in 0..4 {
            assert!(
                (actual[i] - expected[i]).abs() <= eps,
                "lane {i}: actual {} != expected {} (eps {eps})",
                actual[i],
                expected[i]
            );
        }
    }

    #[test]
    fn disassembles_mac_mov_and_final_flag() {
        // MOV oT2.xyzw, v11
        let non_final = parse_step(&[0x0000_0000, 0x0020_161B, 0x0836_106C, 0x2070_F858]).unwrap();
        assert!(!non_final.is_final);
        assert_eq!(non_final.mac.opcode, Opcode::Mov);
        assert_eq!(non_final.ilu.opcode, Opcode::Nop);
        assert_eq!(
            non_final.mac.outputs[0],
            Output { reg_type: RegisterType::Output, index: 11, writemask: Writemask::XYZW }
        );
        assert_eq!(
            non_final.mac.inputs[0],
            Input { reg_type: RegisterType::Input, index: 11, ..Input::default() }
        );

        let final_step = parse_step(&[0x0000_0000, 0x0020_161B, 0x0836_106C, 0x2070_F859]).unwrap();
        assert!(final_step.is_final);
        assert_eq!(final_step.mac, non_final.mac);
    }

    #[test]
    fn disassembles_mac_mad_with_r12_and_swizzle() {
        // MAD oPos.xyz, R12, R1.x, c[59] (final)
        let step = parse_step(&[0x0000_0000, 0x0087_601B, 0xC400_286C, 0x3070_E801]).unwrap();
        assert!(step.is_final);
        assert_eq!(step.mac.opcode, Opcode::Mad);
        assert_eq!(
            step.mac.outputs[0],
            Output { reg_type: RegisterType::Output, index: 0, writemask: Writemask::XYZ }
        );
        assert_eq!(step.mac.inputs[0].reg_type, RegisterType::Temporary);
        assert_eq!(step.mac.inputs[0].index, 12);
        assert_eq!(step.mac.inputs[1].reg_type, RegisterType::Temporary);
        assert_eq!(step.mac.inputs[1].index, 1);
        assert_eq!(step.mac.inputs[1].swizzle, [Swizzle::X; 4]);
        assert_eq!(step.mac.inputs[2].reg_type, RegisterType::Context);
        assert_eq!(step.mac.inputs[2].index, 59);
    }

    #[test]
    fn disassembles_relative_add_with_negation_and_swizzles() {
        // ADD R0.xy, c[A0+121].zw, -c[A0+121].xy
        let step = parse_step(&[0x0000_0000, 0x006F_20BF, 0x9C00_1456, 0x7C00_0002]).unwrap();
        assert_eq!(step.mac.opcode, Opcode::Add);
        assert_eq!(
            step.mac.outputs[0],
            Output { reg_type: RegisterType::Temporary, index: 0, writemask: Writemask::XY }
        );
        assert_eq!(
            step.mac.inputs[0],
            Input {
                reg_type: RegisterType::Context,
                index: 121,
                swizzle: [Swizzle::Z, Swizzle::W, Swizzle::W, Swizzle::W],
                is_negated: false,
                is_relative: true,
            }
        );
        assert_eq!(
            step.mac.inputs[1],
            Input {
                reg_type: RegisterType::Context,
                index: 121,
                swizzle: [Swizzle::X, Swizzle::Y, Swizzle::Y, Swizzle::Y],
                is_negated: true,
                is_relative: true,
            }
        );
    }

    #[test]
    fn disassembles_paired_dp4_and_rsq_targeting_r1() {
        // DP4 oPos.x, R6, c[96] + RSQ R1.x, R2.x
        let step = parse_step(&[0x0000_0000, 0x08EC_001B, 0x6436_1800, 0x90A8_8800]).unwrap();
        assert_eq!(step.mac.opcode, Opcode::Dp4);
        assert_eq!(
            step.mac.outputs[0],
            Output { reg_type: RegisterType::Output, index: 0, writemask: Writemask::X }
        );
        assert_eq!(step.mac.inputs[0].reg_type, RegisterType::Temporary);
        assert_eq!(step.mac.inputs[0].index, 6);
        assert_eq!(step.mac.inputs[1].reg_type, RegisterType::Context);
        assert_eq!(step.mac.inputs[1].index, 96);

        assert_eq!(step.ilu.opcode, Opcode::Rsq);
        assert_eq!(
            step.ilu.outputs[0],
            Output { reg_type: RegisterType::Temporary, index: 1, writemask: Writemask::X }
        );
        assert_eq!(step.ilu.inputs[0].reg_type, RegisterType::Temporary);
        assert_eq!(step.ilu.inputs[0].index, 2);
        assert_eq!(step.ilu.inputs[0].swizzle, [Swizzle::X; 4]);
    }

    #[test]
    fn disassembles_split_c_temp_register_index_and_multi_output() {
        // DP4 oPos.z, R6, c[98] + DP4 R0.x, R6, c[98]
        let multi = parse_step(&[0x0000_0000, 0x00EC_401B, 0x6436_5800, 0x2800_2800]).unwrap();
        assert_eq!(multi.mac.opcode, Opcode::Dp4);
        assert_eq!(
            multi.mac.outputs[0],
            Output { reg_type: RegisterType::Temporary, index: 0, writemask: Writemask::X }
        );
        assert_eq!(
            multi.mac.outputs[1],
            Output { reg_type: RegisterType::Output, index: 0, writemask: Writemask::Z }
        );

        // RCP R5, R11 and RCP R6, R12 exercise the split 4-bit C temp index.
        let rcp_r11 = parse_step(&[0x0000_0000, 0x0400_001B, 0x0836_106E, 0xD05F_0FF8]).unwrap();
        assert_eq!(rcp_r11.ilu.opcode, Opcode::Rcp);
        assert_eq!(rcp_r11.ilu.outputs[0].index, 5);
        assert_eq!(rcp_r11.ilu.inputs[0].index, 11);

        let rcp_r12 = parse_step(&[0x0000_0000, 0x0400_001B, 0x0836_106F, 0x106F_0FF8]).unwrap();
        assert_eq!(rcp_r12.ilu.outputs[0].index, 6);
        assert_eq!(rcp_r12.ilu.inputs[0].index, 12);
    }

    #[test]
    fn disassembles_arl_and_rejects_bad_encodings() {
        // ARL A0, R0.x
        let arl = parse_step(&[0x0000_0000, 0x01A0_0000, 0x0436_106C, 0x2070_0FF8]).unwrap();
        assert_eq!(arl.mac.opcode, Opcode::Arl);
        assert_eq!(
            arl.mac.outputs[0],
            Output { reg_type: RegisterType::Address, index: 0, writemask: Writemask::NONE }
        );
        assert_eq!(arl.mac.inputs[0].reg_type, RegisterType::Temporary);
        assert_eq!(arl.mac.inputs[0].index, 0);

        // ARL with a MAC temp writemask must report ArlConflict.
        let arl_conflict = parse_step(&[0x0000_0000, 0x01A0_0000, 0x0436_106C, 0x2F70_0FF8]);
        assert_eq!(arl_conflict, Err(ParseError::ArlConflict));

        // MAC opcode 14 and 15 are invalid.
        let bad_mac = parse_step(&[0x0000_0000, 14 << 21, 0, 0]);
        assert_eq!(bad_mac, Err(ParseError::BadMacOpcode(14)));

        // Program length checks.
        assert_eq!(parse_program(&[]), Err(ParseError::BadProgramSize));
        assert_eq!(
            parse_program(&[[0; 4]; MAX_TRANSFORM_PROGRAM_LENGTH + 1]),
            Err(ParseError::BadProgramSize)
        );
        assert_eq!(parse_program_words(&[0, 0, 0]), Err(ParseError::BadProgramSize));
    }

    #[test]
    fn executes_all_mac_operations_accurately() {
        let a = [1.0, 2.0, -3.0, 4.0];
        let b = [5.0, -6.0, 7.0, 8.0];
        let c = [0.5, 1.5, 2.5, 3.5];

        assert_eq!(op_mov(a), a);
        assert_eq!(op_mul(a, b), [5.0, -12.0, -21.0, 32.0]);
        assert_eq!(op_add(a, b), [6.0, -4.0, 4.0, 12.0]);
        assert_eq!(op_mad(a, b, c), [5.5, -10.5, -18.5, 35.5]);
        assert_eq!(op_dp3(a, b), [-28.0; 4]);
        assert_eq!(op_dph(a, b), [-20.0; 4]);
        assert_eq!(op_dp4(a, b), [4.0; 4]);
        assert_eq!(op_dst(a, b), [1.0, -12.0, -3.0, 8.0]);
        assert_eq!(op_min(a, b), [1.0, -6.0, -3.0, 4.0]);
        assert_eq!(op_max(a, b), [5.0, 2.0, 7.0, 8.0]);

        // Finite overflow clamps to +/- f32::MAX instead of +/- inf.
        let big = [f32::MAX, -f32::MAX, f32::INFINITY, 2.0];
        let two = [2.0, 2.0, 2.0, 3.0];
        let mul_ovf = op_mul(big, two);
        assert_eq!(mul_ovf[0], f32::MAX);
        assert_eq!(mul_ovf[1], f32::MIN);
        assert_eq!(mul_ovf[2], f32::INFINITY);
        assert_eq!(mul_ovf[3], 6.0);

        // SLT / SGE including NV2A -0.0 < +0.0 rule.
        assert_eq!(op_slt([-0.0, 0.0, 1.0, -2.0], [0.0, -0.0, 1.0, -1.0]), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(op_sge([-0.0, 0.0, 1.0, -2.0], [0.0, -0.0, 1.0, -1.0]), [0.0, 1.0, 1.0, 0.0]);

        // ARL rounding bias.
        assert_eq!(op_arl([10.0, 0.0, 0.0, 0.0]), [10.0; 4]);
        assert_eq!(op_arl([10.12345, 0.0, 0.0, 0.0]), [10.0; 4]);
        assert_eq!(op_arl([9.999999, 0.0, 0.0, 0.0]), [10.0; 4]);
    }

    #[test]
    fn executes_all_ilu_operations_accurately() {
        // RCP
        assert_eq!(op_rcp([1.0, 0.0, 0.0, 0.0]), [1.0; 4]);
        assert_eq!(op_rcp([4.0, 0.0, 0.0, 0.0]), [0.25; 4]);
        assert_eq!(op_rcp([0.0, 0.0, 0.0, 0.0]), [f32::INFINITY; 4]);
        assert_eq!(op_rcp([-0.0, 0.0, 0.0, 0.0]), [f32::NEG_INFINITY; 4]);

        // RCC
        assert_eq!(op_rcc([1.0, 0.0, 0.0, 0.0]), [1.0; 4]);
        assert_eq!(op_rcc([2.0, 0.0, 0.0, 0.0]), [0.5; 4]);
        assert_eq!(op_rcc([0.0, 0.0, 0.0, 0.0]), [f32::from_bits(0x5F80_0000); 4]);
        assert_eq!(op_rcc([-0.0, 0.0, 0.0, 0.0]), [f32::from_bits(0xDF80_0000); 4]);
        assert_eq!(op_rcc([1.0e30, 0.0, 0.0, 0.0]), [5.421_01e-20; 4]);
        assert_eq!(op_rcc([-1.0e30, 0.0, 0.0, 0.0]), [-5.421_01e-20; 4]);

        // RSQ
        assert_eq!(op_rsq([1.0, 0.0, 0.0, 0.0]), [1.0; 4]);
        assert_eq!(op_rsq([0.0, 0.0, 0.0, 0.0]), [f32::INFINITY; 4]);
        assert_eq!(op_rsq([-4.0, 0.0, 0.0, 0.0]), [0.5; 4]);

        // EXP
        assert_vec_close(op_exp([2.5, 0.0, 0.0, 0.0]), [4.0, 0.5, 2.0_f32.powf(2.5), 1.0], 1e-5);

        // LOG (positive, sub-unit, zero, infinity)
        assert_vec_close(op_log([6.0, 0.0, 0.0, 0.0]), [2.0, 1.5, 6.0_f32.log2(), 1.0], 1e-5);
        assert_vec_close(op_log([-0.5, 0.0, 0.0, 0.0]), [-1.0, 1.0, -1.0, 1.0], 1e-6);
        assert_eq!(op_log([0.0, 0.0, 0.0, 0.0]), [f32::NEG_INFINITY, 1.0, f32::NEG_INFINITY, 1.0]);
        assert_eq!(
            op_log([f32::NEG_INFINITY, 0.0, 0.0, 0.0]),
            [f32::INFINITY, 1.0, f32::INFINITY, 1.0]
        );

        // LIT
        assert_vec_close(op_lit([0.5, 0.5, 0.0, 2.0]), [1.0, 0.5, 0.25, 1.0], 1e-6);
        assert_eq!(op_lit([-0.5, 0.5, 0.0, 2.0]), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(op_lit([0.5, -0.5, 0.0, 2.0]), [1.0, 0.5, 0.0, 1.0]);
    }

    #[test]
    fn paired_mac_and_ilu_snapshot_inputs_before_writeback_and_order_mac_then_ilu() {
        let mut state = ExecutionState::new();
        state.temp_regs[1] = [2.0, 4.0, 8.0, 16.0];
        state.context_regs[0] = [10.0, 20.0, 30.0, 40.0];

        // Paired step:
        //   MAC: ADD r1.xyzw, r1, c0   -> [12, 24, 38, 56]
        //   ILU: RCP r1.xw, r1.x       -> 1 / OLD r1.x = 0.5, overwrites x and w after MAC
        let step = Step {
            mac: Operation {
                opcode: Opcode::Add,
                outputs: [
                    Output {
                        reg_type: RegisterType::Temporary,
                        index: 1,
                        writemask: Writemask::XYZW,
                    },
                    Output::default(),
                ],
                inputs: [
                    Input { reg_type: RegisterType::Temporary, index: 1, ..Input::default() },
                    Input { reg_type: RegisterType::Context, index: 0, ..Input::default() },
                    Input::default(),
                ],
            },
            ilu: Operation {
                opcode: Opcode::Rcp,
                outputs: [
                    Output {
                        reg_type: RegisterType::Temporary,
                        index: 1,
                        writemask: Writemask::XW,
                    },
                    Output::default(),
                ],
                inputs: [
                    Input {
                        reg_type: RegisterType::Temporary,
                        index: 1,
                        swizzle: [Swizzle::X; 4],
                        ..Input::default()
                    },
                    Input::default(),
                    Input::default(),
                ],
            },
            is_final: true,
        };

        apply_step(&mut state, &step);

        // ILU must have read the pre-MAC r1.x (2.0 -> rcp 0.5) and written
        // lanes x and w after MAC wrote all four lanes.
        assert_eq!(state.temp_regs[1], [0.5, 24.0, 38.0, 0.5]);
    }

    #[test]
    fn arl_and_relative_context_indexing_read_offset_constant() {
        // Step 0: ARL A0, R0.x (decoded from microcode)
        let s0 = parse_step(&[0x0000_0000, 0x01A0_0000, 0x0436_106C, 0x2070_0FF8]).unwrap();
        // Step 1: ADD R0.xy, c[A0+121].zw, -c[A0+121].xy (decoded from microcode)
        let mut s1 = parse_step(&[0x0000_0000, 0x006F_20BF, 0x9C00_1456, 0x7C00_0002]).unwrap();
        s1.is_final = true;

        let program = Program { steps: vec![s0, s1] };
        let mut state = ExecutionState::new();
        // Values within 1/16384 of an integer round up (Ed, Edd n Eddy bias),
        // while 4.9999 (distance 1/10000 > 1/16384) floors to 4.
        state.temp_regs[0] = [4.99995, 0.0, 99.0, 88.0];
        // A0 = floor(4.99995 + 1/16384) = 5 -> reads c[126].
        state.context_regs[126] = [1.0, 2.0, 10.0, 20.0];

        execute(&mut state, &program);

        assert_eq!(state.address_reg[0], 5.0);
        // R0.x = c[126].z - c[126].x = 9.0, R0.y = c[126].w - c[126].y = 18.0;
        // R0.zw untouched by XY writemask.
        assert_eq!(state.temp_regs[0], [9.0, 18.0, 99.0, 88.0]);

        // Verify 4.9999 stays 4 under the tightened 1/16384 bias and relative
        // out-of-range addressing clamps cleanly to 0..=191.
        let mut state2 = ExecutionState::new();
        state2.temp_regs[0] = [4.9999, 0.0, 0.0, 0.0];
        state2.context_regs[125] = [2.0, 3.0, 12.0, 23.0];
        execute(&mut state2, &program);
        assert_eq!(state2.address_reg[0], 4.0);
        assert_eq!(state2.temp_regs[0][0], 10.0);
        assert_eq!(state2.temp_regs[0][1], 20.0);

        let mut state3 = ExecutionState::new();
        state3.temp_regs[0] = [500.0, 0.0, 0.0, 0.0];
        state3.context_regs[191] = [1.0, 2.0, 7.0, 9.0];
        execute(&mut state3, &program);
        assert_eq!(state3.temp_regs[0][0], 6.0);
        assert_eq!(state3.temp_regs[0][1], 7.0);
    }

    #[test]
    fn r12_read_aliases_output_pos_and_stops_at_final_step() {
        let mut state = ExecutionState::new();
        state.output_regs[OutputRegister::Pos.index()] = [2.0, 3.0, 4.0, 1.0];
        state.temp_regs[1] = [5.0, 0.0, 0.0, 0.0];
        state.context_regs[59] = [10.0, 20.0, 30.0, 40.0];

        // MAD oPos.xyz, R12, R1.x, c[59] (final)
        let mad_final = parse_step(&[0x0000_0000, 0x0087_601B, 0xC400_286C, 0x3070_E801]).unwrap();
        // A trailing step that must NOT run because mad_final has is_final = true.
        let unreachable =
            parse_step(&[0x0000_0000, 0x0020_161B, 0x0836_106C, 0x2070_F858]).unwrap();

        state.input_regs[11] = [7.0, 8.0, 9.0, 10.0];
        let program = Program { steps: vec![mad_final, unreachable] };
        execute(&mut state, &program);

        assert_eq!(state.output(OutputRegister::Pos), [20.0, 35.0, 50.0, 1.0]);
        assert_eq!(state.output(OutputRegister::Tex2), [0.0; 4]);
    }

    #[test]
    fn execute_track_context_writes_marks_only_written_slots() {
        // Step 0: DPH c[15].xy, v4, c[10] (decoded from microcode)
        let s0 = parse_step(&[0x0000_0000, 0x00C1_481B, 0x0836_186C, 0x2070_C078]).unwrap();
        // Step 1: ILU MOV c[42].zw, v11 (final)
        let s1 = Step {
            mac: Operation::default(),
            ilu: Operation {
                opcode: Opcode::Mov,
                outputs: [
                    Output { reg_type: RegisterType::Context, index: 42, writemask: Writemask::ZW },
                    Output::default(),
                ],
                inputs: [
                    Input { reg_type: RegisterType::Input, index: 11, ..Input::default() },
                    Input::default(),
                    Input::default(),
                ],
            },
            is_final: true,
        };

        let mut state = ExecutionState::new();
        state.input_regs[4] = [1.0, 2.0, 3.0, 999.0];
        state.context_regs[10] = [4.0, 5.0, 6.0, 7.0]; // dph = 4+10+18+7 = 39
        state.input_regs[11] = [11.0, 22.0, 33.0, 44.0];

        let mut dirty = [false; CONTEXT_REG_COUNT];
        let program = Program { steps: vec![s0, s1] };
        execute_track_context_writes(&mut state, &program, &mut dirty);

        assert_eq!(state.context_regs[15], [39.0, 39.0, 0.0, 0.0]);
        assert_eq!(state.context_regs[42], [0.0, 0.0, 33.0, 44.0]);

        for (i, &flag) in dirty.iter().enumerate() {
            assert_eq!(flag, i == 15 || i == 42, "context slot {i} dirty mismatch");
        }
    }
}

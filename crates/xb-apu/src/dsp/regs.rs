//! DSP56300 register indices, status bits, memory layout, interrupt vectors, and DMA flags.
//!
//! All numeric constants match the Motorola DSP56300 architecture and the MCPX DSP
//! peripheral layout as emulated in the reference.

#![expect(dead_code, reason = "complete DSP56300 hardware register and DMA map")]

/// Returns a bitmask with the lowest `bits` bits set (`0..32`).
#[must_use]
pub const fn bitmask(bits: u32) -> u32 {
    if bits >= 32 { u32::MAX } else { (1u32 << bits) - 1 }
}

// Operating Mode Register (OMR) bit positions.

/// OMR bit 0: Operating mode A.
pub const DSP_OMR_MA: u32 = 0x00;
/// OMR bit 1: Operating mode B.
pub const DSP_OMR_MB: u32 = 0x01;
/// OMR bit 2: Data ROM enable.
pub const DSP_OMR_DE: u32 = 0x02;
/// OMR bit 6: Stop delay.
pub const DSP_OMR_SD: u32 = 0x06;
/// OMR bit 7: External access.
pub const DSP_OMR_EA: u32 = 0x07;

// Status Register (SR) bit positions.

/// SR bit 0: Carry flag (C).
pub const DSP_SR_C: u32 = 0x00;
/// SR bit 1: Overflow flag (V).
pub const DSP_SR_V: u32 = 0x01;
/// SR bit 2: Zero flag (Z).
pub const DSP_SR_Z: u32 = 0x02;
/// SR bit 3: Negative flag (N).
pub const DSP_SR_N: u32 = 0x03;
/// SR bit 4: Unnormalized flag (U).
pub const DSP_SR_U: u32 = 0x04;
/// SR bit 5: Extension flag (E).
pub const DSP_SR_E: u32 = 0x05;
/// SR bit 6: Limit flag (L, sticky).
pub const DSP_SR_L: u32 = 0x06;
/// SR bit 7: Scaling flag (S, sticky).
pub const DSP_SR_S: u32 = 0x07;
/// SR bit 8: Interrupt mask bit 0 (I0).
pub const DSP_SR_I0: u32 = 0x08;
/// SR bit 9: Interrupt mask bit 1 (I1).
pub const DSP_SR_I1: u32 = 0x09;
/// SR bit 10: Scaling mode bit 0 (S0).
pub const DSP_SR_S0: u32 = 0x0A;
/// SR bit 11: Scaling mode bit 1 (S1).
pub const DSP_SR_S1: u32 = 0x0B;
/// SR bit 13: Trace mode (T).
pub const DSP_SR_T: u32 = 0x0D;
/// SR bit 15: Loop flag (LF).
pub const DSP_SR_LF: u32 = 0x0F;

/// Extended SR bit 20: Arithmetic saturation mode (SM), stored in `sr_ext`.
pub const DSP_SR_SM_BIT: u32 = 1 << 20;

/// Extended SR mode bits not emulated (DM=14, FV=16, SA=17, RM=21); logged once if written.
pub const DSP_SR_UNSUPPORTED_BITS: u32 = 0x23_4000;

// Stack Pointer (SP) bit positions.

/// SP bit 4: Stack error flag (SE).
pub const DSP_SP_SE: u32 = 0x04;
/// SP bit 5: Stack underflow flag (UF).
pub const DSP_SP_UF: u32 = 0x05;

// Register indices into `DspCore::registers`.

/// Null/unused register slot.
pub const DSP_REG_NULL: usize = 0x00;

/// Data ALU input register X0 (24-bit).
pub const DSP_REG_X0: usize = 0x04;
/// Data ALU input register X1 (24-bit).
pub const DSP_REG_X1: usize = 0x05;
/// Data ALU input register Y0 (24-bit).
pub const DSP_REG_Y0: usize = 0x06;
/// Data ALU input register Y1 (24-bit).
pub const DSP_REG_Y1: usize = 0x07;
/// Accumulator A low 24 bits (bits 23:0).
pub const DSP_REG_A0: usize = 0x08;
/// Accumulator B low 24 bits (bits 23:0).
pub const DSP_REG_B0: usize = 0x09;
/// Accumulator A extension byte (bits 55:48).
pub const DSP_REG_A2: usize = 0x0A;
/// Accumulator B extension byte (bits 55:48).
pub const DSP_REG_B2: usize = 0x0B;
/// Accumulator A middle 24 bits (bits 47:24).
pub const DSP_REG_A1: usize = 0x0C;
/// Accumulator B middle 24 bits (bits 47:24).
pub const DSP_REG_B1: usize = 0x0D;
/// Pseudo-register index for full accumulator A (56-bit).
pub const DSP_REG_A: usize = 0x0E;
/// Pseudo-register index for full accumulator B (56-bit).
pub const DSP_REG_B: usize = 0x0F;

/// Address register R0 (16-bit).
pub const DSP_REG_R0: usize = 0x10;
/// Address register R1 (16-bit).
pub const DSP_REG_R1: usize = 0x11;
/// Address register R2 (16-bit).
pub const DSP_REG_R2: usize = 0x12;
/// Address register R3 (16-bit).
pub const DSP_REG_R3: usize = 0x13;
/// Address register R4 (16-bit).
pub const DSP_REG_R4: usize = 0x14;
/// Address register R5 (16-bit).
pub const DSP_REG_R5: usize = 0x15;
/// Address register R6 (16-bit).
pub const DSP_REG_R6: usize = 0x16;
/// Address register R7 (16-bit).
pub const DSP_REG_R7: usize = 0x17;

/// Address offset register N0 (16-bit).
pub const DSP_REG_N0: usize = 0x18;
/// Address offset register N1 (16-bit).
pub const DSP_REG_N1: usize = 0x19;
/// Address offset register N2 (16-bit).
pub const DSP_REG_N2: usize = 0x1A;
/// Address offset register N3 (16-bit).
pub const DSP_REG_N3: usize = 0x1B;
/// Address offset register N4 (16-bit).
pub const DSP_REG_N4: usize = 0x1C;
/// Address offset register N5 (16-bit).
pub const DSP_REG_N5: usize = 0x1D;
/// Address offset register N6 (16-bit).
pub const DSP_REG_N6: usize = 0x1E;
/// Address offset register N7 (16-bit).
pub const DSP_REG_N7: usize = 0x1F;

/// Address modifier register M0 (16-bit).
pub const DSP_REG_M0: usize = 0x20;
/// Address modifier register M1 (16-bit).
pub const DSP_REG_M1: usize = 0x21;
/// Address modifier register M2 (16-bit).
pub const DSP_REG_M2: usize = 0x22;
/// Address modifier register M3 (16-bit).
pub const DSP_REG_M3: usize = 0x23;
/// Address modifier register M4 (16-bit).
pub const DSP_REG_M4: usize = 0x24;
/// Address modifier register M5 (16-bit).
pub const DSP_REG_M5: usize = 0x25;
/// Address modifier register M6 (16-bit).
pub const DSP_REG_M6: usize = 0x26;
/// Address modifier register M7 (16-bit).
pub const DSP_REG_M7: usize = 0x27;

/// Saved loop counter used during `REP` execution.
pub const DSP_REG_LCSAVE: usize = 0x30;

/// Status register SR (low 16 bits; bits 23:16 live in `sr_ext`).
pub const DSP_REG_SR: usize = 0x39;
/// Operating mode register OMR (8-bit).
pub const DSP_REG_OMR: usize = 0x3A;
/// Stack pointer SP (6-bit).
pub const DSP_REG_SP: usize = 0x3B;
/// System stack high word SSH (16-bit).
pub const DSP_REG_SSH: usize = 0x3C;
/// System stack low word SSL (16-bit).
pub const DSP_REG_SSL: usize = 0x3D;
/// Hardware loop end address LA (16-bit).
pub const DSP_REG_LA: usize = 0x3E;
/// Hardware loop counter LC (16-bit).
pub const DSP_REG_LC: usize = 0x3F;

/// Total number of slots in the DSP register file.
pub const DSP_REG_MAX: usize = 0x40;

/// Bit width of each register slot in `DspCore::registers`.
pub const REGISTERS_MASK: [u32; DSP_REG_MAX] = [
    0, 0, 0, 0, // 0x00..=0x03
    24, 24, 24, 24, // X0, X1, Y0, Y1
    24, 24, 8, 8, // A0, B0, A2, B2
    24, 24, 24, 24, // A1, B1, A, B
    16, 16, 16, 16, // R0..=R3
    16, 16, 16, 16, // R4..=R7
    16, 16, 16, 16, // N0..=N3
    16, 16, 16, 16, // N4..=N7
    16, 16, 16, 16, // M0..=M3
    16, 16, 16, 16, // M4..=M7
    0, 0, 0, 0, // 0x28..=0x2B
    0, 0, 0, 0, // 0x2C..=0x2F
    0, 0, 0, 0, // 0x30..=0x33
    0, 0, 0, 0, // 0x34..=0x37
    0, 16, 8, 6, // 0x38, SR, OMR, SP
    16, 16, 16, 16, // SSH, SSL, LA, LC
];

/// Source and destination register pairs for `Tcc S1, D1` (`JJJd` field).
pub const REGISTERS_TCC: [[usize; 2]; 16] = [
    [DSP_REG_B, DSP_REG_A],
    [DSP_REG_A, DSP_REG_B],
    [DSP_REG_NULL, DSP_REG_NULL],
    [DSP_REG_NULL, DSP_REG_NULL],
    [DSP_REG_NULL, DSP_REG_NULL],
    [DSP_REG_NULL, DSP_REG_NULL],
    [DSP_REG_NULL, DSP_REG_NULL],
    [DSP_REG_NULL, DSP_REG_NULL],
    [DSP_REG_X0, DSP_REG_A],
    [DSP_REG_X0, DSP_REG_B],
    [DSP_REG_Y0, DSP_REG_A],
    [DSP_REG_Y0, DSP_REG_B],
    [DSP_REG_X1, DSP_REG_A],
    [DSP_REG_X1, DSP_REG_B],
    [DSP_REG_Y1, DSP_REG_A],
    [DSP_REG_Y1, DSP_REG_B],
];

// Memory spaces and sizes.

/// X data memory space identifier.
pub const DSP_SPACE_X: u32 = 0x00;
/// Y data memory space identifier.
pub const DSP_SPACE_Y: u32 = 0x01;
/// P program memory space identifier.
pub const DSP_SPACE_P: u32 = 0x02;

/// Number of 24-bit words in X RAM.
pub const DSP_XRAM_SIZE: usize = 4096;
/// Number of 24-bit words in Y RAM.
pub const DSP_YRAM_SIZE: usize = 2048;
/// Number of 24-bit words in P RAM.
pub const DSP_PRAM_SIZE: usize = 4096;

/// Base X-memory address of the 1024-word mix buffer (`X:0x1400..0x1800`).
pub const DSP_MIXBUFFER_BASE: u32 = 0x00_1400;
/// Alias X-memory address of the mix buffer (`X:0x0C00..0x1000`).
pub const DSP_MIXBUFFER_ALIAS: u32 = 0x00_0C00;
/// Number of 24-bit words in the mix buffer (32 mixbins x 32 samples).
pub const DSP_MIXBUFFER_SIZE: usize = 1024;

/// Base X-memory address of memory-mapped peripherals (`X:0xFFFF80..=0xFFFFFF`).
pub const DSP_PERIPH_BASE: u32 = 0xFF_FF80;
/// Number of peripheral register words.
pub const DSP_PERIPH_SIZE: usize = 128;

// Core interrupt pipeline states and vector indices.

/// No interrupt active in the pipeline.
pub const DSP_INTERRUPT_NONE: u16 = 0x0;
/// Interrupts temporarily disabled while servicing a fast/pending interrupt.
pub const DSP_INTERRUPT_DISABLED: u16 = 0x1;
/// Long interrupt in progress (JSR at the interrupt vector).
pub const DSP_INTERRUPT_LONG: u16 = 0x2;

/// Number of core interrupt sources tracked in `DspCore`.
pub const DSP_INTER_COUNT: usize = 12;

/// Hardware reset interrupt index.
pub const DSP_INTER_RESET: usize = 0x0;
/// Illegal instruction interrupt index.
pub const DSP_INTER_ILLEGAL: usize = 0x1;
/// Stack error (overflow/underflow) interrupt index.
pub const DSP_INTER_STACK_ERROR: usize = 0x2;
/// Trace interrupt index.
pub const DSP_INTER_TRACE: usize = 0x3;
/// Software interrupt (SWI) index.
pub const DSP_INTER_SWI: usize = 0x4;
/// Host command interrupt index.
pub const DSP_INTER_HOST_COMMAND: usize = 0x5;
/// Host receive data interrupt index.
pub const DSP_INTER_HOST_RCV_DATA: usize = 0x6;
/// Host transmit data interrupt index.
pub const DSP_INTER_HOST_TRX_DATA: usize = 0x7;
/// SSI receive data with exception interrupt index.
pub const DSP_INTER_SSI_RCV_DATA_E: usize = 0x8;
/// SSI receive data interrupt index.
pub const DSP_INTER_SSI_RCV_DATA: usize = 0x9;
/// SSI transmit data with exception interrupt index.
pub const DSP_INTER_SSI_TRX_DATA_E: usize = 0xA;
/// SSI transmit data interrupt index.
pub const DSP_INTER_SSI_TRX_DATA: usize = 0xB;

/// Program-memory vector addresses for each core interrupt source.
pub const DSP_INTERRUPT_VECTORS: [u16; DSP_INTER_COUNT] =
    [0x00, 0x3E, 0x02, 0x04, 0x06, 0xFF, 0x20, 0x22, 0x0E, 0x0C, 0x12, 0x10];

/// Human-readable names for each core interrupt source (for debug logging).
pub const DSP_INTERRUPT_NAMES: [&str; DSP_INTER_COUNT] = [
    "Reset",
    "Illegal",
    "Stack Error",
    "Trace",
    "Swi",
    "Host Command",
    "Host receive",
    "Host transmit",
    "SSI receive with exception",
    "SSI receive",
    "SSI transmit with exception",
    "SSI transmit",
];

// MCPX DSP peripheral interrupt register (`X:0xFFFFC5`) bits.

/// Frame abort interrupt flag.
pub const INTERRUPT_ABORT_FRAME: u32 = 1 << 0;
/// Frame start interrupt flag.
pub const INTERRUPT_START_FRAME: u32 = 1 << 1;
/// DMA end-of-list (EOL) interrupt flag.
pub const INTERRUPT_DMA_EOL: u32 = 1 << 7;

// MCPX DSP DMA register bitfields.

/// DMA configuration: autostart bit.
pub const DMA_CONFIGURATION_AUTOSTART: u32 = 1 << 0;
/// DMA configuration: autoready bit.
pub const DMA_CONFIGURATION_AUTOREADY: u32 = 1 << 1;
/// DMA configuration: clear interrupt-on-completion bit.
pub const DMA_CONFIGURATION_IOC_CLEAR: u32 = 1 << 2;
/// DMA configuration: clear end-of-list bit.
pub const DMA_CONFIGURATION_EOL_CLEAR: u32 = 1 << 3;
/// DMA configuration: clear error bit.
pub const DMA_CONFIGURATION_ERR_CLEAR: u32 = 1 << 4;

/// DMA control: 3-bit action mask.
pub const DMA_CONTROL_ACTION: u32 = 0x7;
/// DMA control action: no operation.
pub const DMA_CONTROL_ACTION_NOP: u32 = 0;
/// DMA control action: start DMA engine.
pub const DMA_CONTROL_ACTION_START: u32 = 1;
/// DMA control action: stop DMA engine.
pub const DMA_CONTROL_ACTION_STOP: u32 = 2;
/// DMA control action: freeze DMA engine.
pub const DMA_CONTROL_ACTION_FREEZE: u32 = 3;
/// DMA control action: unfreeze DMA engine.
pub const DMA_CONTROL_ACTION_UNFREEZE: u32 = 4;
/// DMA control action: abort DMA transfer.
pub const DMA_CONTROL_ACTION_ABORT: u32 = 5;
/// DMA control status: engine frozen.
pub const DMA_CONTROL_FROZEN: u32 = 1 << 3;
/// DMA control status: engine running.
pub const DMA_CONTROL_RUNNING: u32 = 1 << 4;
/// DMA control status: engine stopped.
pub const DMA_CONTROL_STOPPED: u32 = 1 << 5;

/// DMA descriptor node pointer: 14-bit DSP address mask.
pub const NODE_POINTER_VAL: u32 = 0x3FFF;
/// DMA descriptor node pointer: end-of-list bit.
pub const NODE_POINTER_EOL: u32 = 1 << 14;

/// DMA descriptor control word: transfer direction (`1` = DSP to RAM, `0` = RAM to DSP).
pub const NODE_CONTROL_DIRECTION: u32 = 1 << 1;

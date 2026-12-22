//! Motorola DSP56300 instruction decoder, parallel move dispatcher, and ALU/control execution.
//!
//! Covers every instruction, parallel move form, addressing mode (linear, modulo, bit-reverse),
//! 56-bit accumulator operation, and arithmetic saturation mode (`SR.SM`) implemented in the
//! reference.

use std::sync::atomic::{AtomicBool, Ordering};

use super::cpu::{
    DspCore, DspPeriph, OPCACHE_UNDEFINED, dsp_abs56, dsp_add56, dsp_asl56, dsp_asr56, dsp_mul56,
    dsp_rnd56, dsp_signextend, dsp_sub56,
};
use super::regs::{
    DSP_INTER_ILLEGAL, DSP_INTERRUPT_DISABLED, DSP_INTERRUPT_LONG, DSP_REG_A, DSP_REG_A0,
    DSP_REG_A1, DSP_REG_A2, DSP_REG_B, DSP_REG_B0, DSP_REG_B1, DSP_REG_B2, DSP_REG_LA, DSP_REG_LC,
    DSP_REG_LCSAVE, DSP_REG_M0, DSP_REG_N0, DSP_REG_NULL, DSP_REG_OMR, DSP_REG_R0, DSP_REG_SR,
    DSP_REG_SSH, DSP_REG_X0, DSP_REG_X1, DSP_REG_Y0, DSP_REG_Y1, DSP_SPACE_P, DSP_SPACE_X,
    DSP_SPACE_Y, DSP_SR_C, DSP_SR_E, DSP_SR_L, DSP_SR_LF, DSP_SR_N, DSP_SR_S, DSP_SR_S0,
    DSP_SR_SM_BIT, DSP_SR_U, DSP_SR_UNSUPPORTED_BITS, DSP_SR_V, DSP_SR_Z, REGISTERS_MASK,
    REGISTERS_TCC, bitmask,
};

/// Table A-15: `SSS`/`sss` source/control registers.
const SSS_REG: [usize; 8] = [
    DSP_REG_NULL,
    DSP_REG_NULL,
    DSP_REG_A1,
    DSP_REG_B1,
    DSP_REG_X0,
    DSP_REG_Y0,
    DSP_REG_X1,
    DSP_REG_Y1,
];

/// Table A-15: `qqq` source registers for `INSERT`.
const QQQ_REG: [usize; 8] = [
    DSP_REG_NULL,
    DSP_REG_NULL,
    DSP_REG_A0,
    DSP_REG_B0,
    DSP_REG_X0,
    DSP_REG_Y0,
    DSP_REG_X1,
    DSP_REG_Y1,
];

/// Table A-30: `QQQQ` register pairs for mixed-sign multiplies and `DMAC`.
const QQQQ_REG: [[usize; 2]; 16] = [
    [DSP_REG_X0, DSP_REG_X0],
    [DSP_REG_Y0, DSP_REG_Y0],
    [DSP_REG_X1, DSP_REG_X0],
    [DSP_REG_Y1, DSP_REG_Y0],
    [DSP_REG_X0, DSP_REG_Y1],
    [DSP_REG_Y0, DSP_REG_X0],
    [DSP_REG_X1, DSP_REG_Y0],
    [DSP_REG_Y1, DSP_REG_X1],
    [DSP_REG_X1, DSP_REG_X1],
    [DSP_REG_Y1, DSP_REG_Y1],
    [DSP_REG_X0, DSP_REG_X1],
    [DSP_REG_Y0, DSP_REG_Y1],
    [DSP_REG_Y1, DSP_REG_X0],
    [DSP_REG_X0, DSP_REG_Y0],
    [DSP_REG_Y0, DSP_REG_X1],
    [DSP_REG_X1, DSP_REG_Y1],
];

/// Register pairs for parallel `MPY`/`MPYR`/`MAC`/`MACR` (`opcodes_alu[0x80..=0xFF]`).
const PAR_MUL_PAIR: [[usize; 2]; 8] = [
    [DSP_REG_X0, DSP_REG_X0],
    [DSP_REG_Y0, DSP_REG_Y0],
    [DSP_REG_X1, DSP_REG_X0],
    [DSP_REG_Y1, DSP_REG_Y0],
    [DSP_REG_X0, DSP_REG_Y1],
    [DSP_REG_Y0, DSP_REG_X0],
    [DSP_REG_X1, DSP_REG_Y0],
    [DSP_REG_Y1, DSP_REG_X1],
];

/// Source registers for parallel single-operand ALU ops (`opcodes_alu[0x40..=0x7F]`).
const PAR_SRC_REG: [usize; 4] = [DSP_REG_X0, DSP_REG_Y0, DSP_REG_X1, DSP_REG_Y1];

/// Undefined instruction handler: stalls PC, adds artificial cycles, and logs once.
fn emu_undefined(dsp: &mut DspCore) {
    static SAID: AtomicBool = AtomicBool::new(false);
    dsp.cur_inst_len = 0;
    if !SAID.swap(true, Ordering::Relaxed) {
        log::debug!(
            target: "apu",
            "dsp: 0x{:04x}: 0x{:06x} illegal instruction (logged once)",
            dsp.pc,
            dsp.cur_inst
        );
    }
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(100);
}

/// Records the upper 8 bits of a 24-bit SR write in `sr_ext` (supporting SM bit 20)
/// and logs once if unsupported mode bits (DM, FV, SA, RM) are enabled.
fn emu_sr_note(dsp: &mut DspCore, value: u32) {
    static SAID: AtomicBool = AtomicBool::new(false);
    dsp.sr_ext = value & 0xFF_0000;
    if (value & DSP_SR_UNSUPPORTED_BITS) != 0 && !SAID.swap(true, Ordering::Relaxed) {
        log::debug!(
            target: "apu",
            "dsp: 0x{:04x}: SR written with {:06x}, its DM/FV/SA/RM mode bits are not emulated (logged once)",
            dsp.pc,
            value
        );
    }
}

/// Saturates a 56-bit Data ALU result to 48 bits when arithmetic saturation mode (`SR.SM`)
/// is active and bits 55, 48, and 47 differ. Returns `V | L` bits if saturation occurred.
fn emu_sm_sat3(dsp: &DspCore, v: &mut [u32; 3], rounded: bool) -> u16 {
    if (dsp.sr_ext & DSP_SR_SM_BIT) == 0 {
        return 0;
    }
    let b55 = (v[0] >> 7) & 1;
    let b48 = v[0] & 1;
    let b47 = (v[1] >> 23) & 1;
    if b55 == b48 && b48 == b47 {
        return 0;
    }
    if b55 != 0 {
        v[0] = 0xFF;
        v[1] = 0x80_0000;
        v[2] = 0;
    } else {
        v[0] = 0;
        v[1] = 0x7F_FFFF;
        v[2] = if rounded { 0 } else { 0xFF_FFFF };
    }
    (1 << DSP_SR_V) | (1 << DSP_SR_L)
}

/// Applies `SR.SM` saturation to accumulator `d` (`0` = A, `1` = B) and updates E/U/N/Z/V/L.
fn emu_sm_acc(dsp: &mut DspCore, d: usize, rounded: bool) {
    if (dsp.sr_ext & DSP_SR_SM_BIT) == 0 {
        return;
    }
    let mut v = [
        dsp.registers[DSP_REG_A2 + d],
        dsp.registers[DSP_REG_A1 + d],
        dsp.registers[DSP_REG_A0 + d],
    ];
    let f = emu_sm_sat3(dsp, &mut v, rounded);
    if f == 0 {
        return;
    }
    dsp.registers[DSP_REG_A2 + d] = v[0];
    dsp.registers[DSP_REG_A1 + d] = v[1];
    dsp.registers[DSP_REG_A0 + d] = v[2];
    emu_ccr_update_e_u_n_z(dsp, v[0], v[1], v[2]);
    dsp.registers[DSP_REG_SR] |= u32::from(f);
}

/// Classifies whether parallel ALU opcode `op` (`0..=255`) is subject to `SR.SM` saturation:
/// `0` = none, `1` = unrounded destination accumulator, `2` = rounded destination accumulator.
const fn emu_sm_kind(op: u8) -> u8 {
    if op >= 0x80 {
        return if (op & 1) != 0 { 2 } else { 1 };
    }
    if op >= 0x40 {
        let low = op & 7;
        return if low == 0 || low == 4 { 1 } else { 0 };
    }
    match op {
        0x02 | 0x0A | 0x06 | 0x0E // addr, subr
        | 0x10 | 0x18 | 0x14 | 0x1C // add, sub
        | 0x12 | 0x1A | 0x16 | 0x1E // addl, subl
        | 0x20 | 0x28 | 0x30 | 0x38 // add X/Y
        | 0x21 | 0x29 | 0x31 | 0x39 // adc
        | 0x24 | 0x2C | 0x34 | 0x3C // sub X/Y
        | 0x25 | 0x2D | 0x35 | 0x3D // sbc
        | 0x22 | 0x2A | 0x32 | 0x3A // asr, asl
        | 0x26 | 0x2E | 0x36 | 0x3E => 1, // abs, neg
        0x11 | 0x19 => 2, // rnd
        _ => 0,
    }
}

/// Applies `SR.SM` saturation after running parallel ALU opcode `op`.
pub fn alu_sm(dsp: &mut DspCore, op: u8) {
    if (dsp.sr_ext & DSP_SR_SM_BIT) != 0 {
        let kind = emu_sm_kind(op);
        if kind != 0 {
            emu_sm_acc(dsp, ((op >> 3) & 1) as usize, kind == 2);
        }
    }
}

// Effective address calculation and address-register updates.

/// Bit-reversed carry increment for address register `Rn` (`M == 0`).
fn emu_update_rn_bitreverse(dsp: &mut DspCore, numreg: usize) {
    let n_val = dsp.registers[DSP_REG_N0 + numreg];
    let mut revbits = 0u32;
    while revbits < 16 {
        if (n_val & (1 << revbits)) != 0 {
            break;
        }
        revbits += 1;
    }
    revbits += 1;

    let rev_mask = bitmask(revbits);
    let hi_mask = bitmask(16).wrapping_sub(rev_mask);

    let mut r_reg = dsp.registers[DSP_REG_R0 + numreg];
    let mut value = r_reg & hi_mask;
    for i in 0..revbits {
        if (r_reg & (1 << i)) != 0 {
            value |= 1 << (revbits - i - 1);
        }
    }

    value = value.wrapping_add(1) & rev_mask;

    r_reg = (r_reg & hi_mask) | value;
    value = r_reg & hi_mask;
    for i in 0..revbits {
        if (r_reg & (1 << i)) != 0 {
            value |= 1 << (revbits - i - 1);
        }
    }

    dsp.registers[DSP_REG_R0 + numreg] = value;
}

/// Modulo circular buffer address update for address register `Rn` (`1 <= M <= 32767`).
fn emu_update_rn_modulo(dsp: &mut DspCore, numreg: usize, mut modifier: i16) {
    let orig_modifier = modifier;
    let modulo = (dsp.registers[DSP_REG_M0 + numreg] as u16).wrapping_add(1);
    let mut bufsize: u16 = 1;
    let mut bufmask: u16 = 0xFFFF;
    while bufsize < modulo {
        bufsize <<= 1;
        bufmask <<= 1;
    }

    let lobound = (dsp.registers[DSP_REG_R0 + numreg] as u16) & bufmask;
    let hibound = lobound.wrapping_add(modulo).wrapping_sub(1);
    let mut r_reg = dsp.registers[DSP_REG_R0 + numreg] as i16;

    // Preserve exact C integer promotions (u16/i16 promoted to i32 in comparisons).
    let modulo_i = i32::from(modulo);
    let bufsize_i = i32::from(bufsize);
    if i32::from(orig_modifier) > modulo_i {
        while i32::from(modifier) > bufsize_i {
            r_reg = r_reg.wrapping_add(bufsize as i16);
            modifier = modifier.wrapping_sub(bufsize as i16);
        }
        while i32::from(modifier) < -bufsize_i {
            r_reg = r_reg.wrapping_sub(bufsize as i16);
            modifier = modifier.wrapping_add(bufsize as i16);
        }
    }

    r_reg = r_reg.wrapping_add(modifier);

    if i32::from(orig_modifier) != modulo_i {
        if i32::from(r_reg) > i32::from(hibound) {
            r_reg = r_reg.wrapping_sub(modulo as i16);
        } else if i32::from(r_reg) < i32::from(lobound) {
            r_reg = r_reg.wrapping_add(modulo as i16);
        }
    }

    dsp.registers[DSP_REG_R0 + numreg] = u32::from(r_reg as u16);
}

/// Updates address register `R[numreg]` by signed `modifier` using modifier register `M[numreg]`.
pub fn update_rn(dsp: &mut DspCore, numreg: usize, modifier: i16) {
    let m_reg = dsp.registers[DSP_REG_M0 + numreg] as u16;
    if m_reg == 0xFFFF {
        let value = (dsp.registers[DSP_REG_R0 + numreg] as i16).wrapping_add(modifier);
        dsp.registers[DSP_REG_R0 + numreg] = u32::from(value as u16);
    } else if m_reg == 0 {
        emu_update_rn_bitreverse(dsp, numreg);
    } else if m_reg <= 32767 {
        emu_update_rn_modulo(dsp, numreg, modifier);
    }
}

/// Evaluates a 6-bit effective address (`MMM:RRR`), returning `(value_or_addr, is_immediate)`.
fn emu_calc_ea(dsp: &mut DspCore, ea_mode: u32) -> (u32, bool) {
    let mode = (ea_mode >> 3) & bitmask(3);
    let numreg = (ea_mode & bitmask(3)) as usize;
    match mode {
        0 => {
            let addr = dsp.registers[DSP_REG_R0 + numreg];
            let n = (dsp.registers[DSP_REG_N0 + numreg] as i16).wrapping_neg();
            update_rn(dsp, numreg, n);
            (addr, false)
        }
        1 => {
            let addr = dsp.registers[DSP_REG_R0 + numreg];
            let n = dsp.registers[DSP_REG_N0 + numreg] as i16;
            update_rn(dsp, numreg, n);
            (addr, false)
        }
        2 => {
            let addr = dsp.registers[DSP_REG_R0 + numreg];
            update_rn(dsp, numreg, -1);
            (addr, false)
        }
        3 => {
            let addr = dsp.registers[DSP_REG_R0 + numreg];
            update_rn(dsp, numreg, 1);
            (addr, false)
        }
        4 => (dsp.registers[DSP_REG_R0 + numreg], false),
        5 => {
            dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
            let curreg = dsp.registers[DSP_REG_R0 + numreg];
            let n = dsp.registers[DSP_REG_N0 + numreg] as i16;
            update_rn(dsp, numreg, n);
            let addr = dsp.registers[DSP_REG_R0 + numreg];
            dsp.registers[DSP_REG_R0 + numreg] = curreg;
            (addr, false)
        }
        6 => {
            dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
            let word = dsp.read_memory_p(dsp.pc.wrapping_add(1));
            dsp.cur_inst_len += 1;
            (word, numreg != 0)
        }
        _ => {
            dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
            update_rn(dsp, numreg, -1);
            (dsp.registers[DSP_REG_R0 + numreg], false)
        }
    }
}

/// Evaluates a 4-bit DSP56300 condition code (`0..=15`) against SR.
#[must_use]
pub fn calc_cc(dsp: &DspCore, cc_code: u32) -> bool {
    let sr = dsp.registers[DSP_REG_SR];
    let c = (sr >> DSP_SR_C) & 1;
    let v = (sr >> DSP_SR_V) & 1;
    let z = (sr >> DSP_SR_Z) & 1;
    let n = (sr >> DSP_SR_N) & 1;
    let u = (sr >> DSP_SR_U) & 1;
    let e = (sr >> DSP_SR_E) & 1;
    let l = (sr >> DSP_SR_L) & 1;

    match cc_code {
        0 => c == 0,                            // CC (HS)
        1 => (n ^ v) == 0,                      // GE
        2 => z == 0,                            // NE
        3 => n == 0,                            // PL
        4 => (z | ((!u & 1) & (!e & 1))) == 0,  // NN
        5 => e == 0,                            // EC
        6 => l == 0,                            // LC
        7 => (z | (n ^ v)) == 0,                // GT
        8 => c == 1,                            // CS (LO)
        9 => (n ^ v) == 1,                      // LT
        10 => z == 1,                           // EQ
        11 => n == 1,                           // MI
        12 => (z | ((!u & 1) & (!e & 1))) == 1, // NR
        13 => e == 1,                           // ES
        14 => l == 1,                           // LS
        15 => (z | (n ^ v)) == 1,               // LE
        _ => false,
    }
}

/// Updates CCR flags `E`, `U`, `N`, `Z` from a 56-bit result `(ext, msp, lsp)`.
fn emu_ccr_update_e_u_n_z(dsp: &mut DspCore, reg0: u32, reg1: u32, reg2: u32) {
    dsp.registers[DSP_REG_SR] &=
        bitmask(16) - ((1 << DSP_SR_E) | (1 << DSP_SR_U) | (1 << DSP_SR_N) | (1 << DSP_SR_Z));

    let scaling = (dsp.registers[DSP_REG_SR] >> DSP_SR_S0) & bitmask(2);
    match scaling {
        0 => {
            let value_e = (reg0 << 1) + (reg1 >> 23);
            if value_e != 0 && value_e != bitmask(9) {
                dsp.registers[DSP_REG_SR] |= 1 << DSP_SR_E;
            }
            let top = reg1 & 0xC0_0000;
            if top == 0 || top == 0xC0_0000 {
                dsp.registers[DSP_REG_SR] |= 1 << DSP_SR_U;
            }
        }
        1 => {
            if reg0 != 0 && reg0 != bitmask(8) {
                dsp.registers[DSP_REG_SR] |= 1 << DSP_SR_E;
            }
            let value_u = ((reg0 << 1) + (reg1 >> 23)) & 3;
            if value_u == 0 || value_u == 3 {
                dsp.registers[DSP_REG_SR] |= 1 << DSP_SR_U;
            }
        }
        2 => {
            let value_e = (reg0 << 2) + (reg1 >> 22);
            if value_e != 0 && value_e != bitmask(10) {
                dsp.registers[DSP_REG_SR] |= 1 << DSP_SR_E;
            }
            let top = reg1 & 0x60_0000;
            if top == 0 || top == 0x60_0000 {
                dsp.registers[DSP_REG_SR] |= 1 << DSP_SR_U;
            }
        }
        _ => return,
    }

    if reg1 == 0 && reg2 == 0 && reg0 == 0 {
        dsp.registers[DSP_REG_SR] |= 1 << DSP_SR_Z;
    }
    dsp.registers[DSP_REG_SR] |= (reg0 >> 4) & 0x8;
}

/// Reads accumulator `d` (`0` = A, `1` = B) as `[ext, msp, lsp]`.
fn acc_read3(dsp: &DspCore, d: usize) -> [u32; 3] {
    [dsp.registers[DSP_REG_A2 + d], dsp.registers[DSP_REG_A1 + d], dsp.registers[DSP_REG_A0 + d]]
}

/// Writes `[ext, msp, lsp]` into accumulator `d` (`0` = A, `1` = B).
fn acc_write3(dsp: &mut DspCore, d: usize, v: [u32; 3]) {
    dsp.registers[DSP_REG_A2 + d] = v[0];
    dsp.registers[DSP_REG_A1 + d] = v[1];
    dsp.registers[DSP_REG_A0 + d] = v[2];
}

/// Reads accumulator `d` (`0` = A, `1` = B) as a sign-extended 56-bit `i64`.
fn emu_acc_get(dsp: &DspCore, d: usize) -> i64 {
    let v = u64::from(dsp.registers[DSP_REG_A0 + d])
        | (u64::from(dsp.registers[DSP_REG_A1 + d]) << 24)
        | (u64::from(dsp.registers[DSP_REG_A2 + d]) << 48);
    ((v << 8) as i64) >> 8
}

/// Writes a 56-bit value into accumulator `d` (`0` = A, `1` = B).
fn emu_acc_set(dsp: &mut DspCore, d: usize, v: i64) {
    let u = v as u64;
    dsp.registers[DSP_REG_A0 + d] = (u as u32) & bitmask(24);
    dsp.registers[DSP_REG_A1 + d] = ((u >> 24) as u32) & bitmask(24);
    dsp.registers[DSP_REG_A2 + d] = ((u >> 48) as u32) & bitmask(8);
}

/// Updates E/U/N/Z flags from accumulator `d`.
fn emu_acc_eunz(dsp: &mut DspCore, d: usize) {
    emu_ccr_update_e_u_n_z(
        dsp,
        dsp.registers[DSP_REG_A2 + d],
        dsp.registers[DSP_REG_A1 + d],
        dsp.registers[DSP_REG_A0 + d],
    );
}

/// Updates `N` and `Z` from a 24-bit MSP result and clears `V` (used by logical operations).
fn emu_sr_nz24(dsp: &mut DspCore, v: u32) {
    dsp.registers[DSP_REG_SR] &=
        bitmask(16) - ((1 << DSP_SR_N) | (1 << DSP_SR_Z) | (1 << DSP_SR_V));
    dsp.registers[DSP_REG_SR] |= ((v >> 23) & 1) << DSP_SR_N;
    dsp.registers[DSP_REG_SR] |= u32::from(v == 0) << DSP_SR_Z;
}

/// Updates `V` (and sticky `L`) from a 56-bit signed result held in 64 bits.
fn emu_sr_v56(dsp: &mut DspCore, r: i64) {
    let over = u32::from(!(-(1i64 << 55)..(1i64 << 55)).contains(&r));
    dsp.registers[DSP_REG_SR] &= bitmask(16) - (1 << DSP_SR_V);
    dsp.registers[DSP_REG_SR] |= (over << DSP_SR_V) | (over << DSP_SR_L);
}

/// Truncates a 64-bit signed value to 56-bit two's complement (sign-extended back to `i64`).
const fn emu_wrap56(r: i64) -> i64 {
    (((r as u64) << 8) as i64) >> 8
}

/// Constructs a 56-bit operand from a 24-bit word placed in bits 47:24 (sign-extended, LSP=0).
const fn word24_to_56(w: u32) -> [u32; 3] {
    [if (w & (1 << 23)) != 0 { 0xFF } else { 0 }, w, 0]
}

/// Constructs a 56-bit operand from a 48-bit `X` (`X1:X0`) or `Y` (`Y1:Y0`) register pair.
fn xy_pair_to_56(dsp: &DspCore, hi_reg: usize, lo_reg: usize) -> [u32; 3] {
    let hi = dsp.registers[hi_reg];
    [if (hi & (1 << 23)) != 0 { 0xFF } else { 0 }, hi, dsp.registers[lo_reg]]
}

// Parallel ALU execution (`opcodes_alu[0x00..=0xFF]`).

/// Executes one of the 256 Data ALU operations (`op` = low 8 bits of a parallel instruction).
pub fn execute_alu_op(dsp: &mut DspCore, op: u8) {
    if op >= 0x80 {
        let pair = PAR_MUL_PAIR[((op >> 4) & 7) as usize];
        let d = ((op >> 3) & 1) as usize;
        let negate = ((op >> 2) & 1) != 0;
        let is_mac = ((op >> 1) & 1) != 0;
        let is_round = (op & 1) != 0;

        let mut source = [0u32; 3];
        dsp_mul56(dsp.registers[pair[0]], dsp.registers[pair[1]], &mut source, negate);

        if is_mac {
            let mut dest = acc_read3(dsp, d);
            let mut newsr = dsp_add56(&source, &mut dest);
            if is_round {
                newsr ^= dsp_rnd56(dsp, &mut dest);
            }
            acc_write3(dsp, d, dest);
            emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - (1 << DSP_SR_V);
            dsp.registers[DSP_REG_SR] |= u32::from(newsr) & 0xFE;
        } else {
            if is_round {
                let _ = dsp_rnd56(dsp, &mut source);
            }
            acc_write3(dsp, d, source);
            emu_ccr_update_e_u_n_z(dsp, source[0], source[1], source[2]);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - (1 << DSP_SR_V);
        }
        return;
    }

    if op >= 0x40 {
        let src_reg = PAR_SRC_REG[((op >> 4) & 3) as usize];
        let d = ((op >> 3) & 1) as usize;
        let src_val = dsp.registers[src_reg];
        match op & 7 {
            0 => {
                // ADD S, D
                let source = word24_to_56(src_val);
                let mut dest = acc_read3(dsp, d);
                let newsr = dsp_add56(&source, &mut dest);
                acc_write3(dsp, d, dest);
                emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
                dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
                dsp.registers[DSP_REG_SR] |= u32::from(newsr);
            }
            1 => {
                // TFR S, D
                acc_write3(dsp, d, word24_to_56(src_val));
            }
            2 => {
                // OR S, D
                let reg = DSP_REG_A1 + d;
                dsp.registers[reg] = (dsp.registers[reg] | src_val) & bitmask(24);
                emu_sr_nz24(dsp, dsp.registers[reg]);
            }
            3 => {
                // EOR S, D
                let reg = DSP_REG_A1 + d;
                dsp.registers[reg] = (dsp.registers[reg] ^ src_val) & bitmask(24);
                emu_sr_nz24(dsp, dsp.registers[reg]);
            }
            4 => {
                // SUB S, D
                let source = word24_to_56(src_val);
                let mut dest = acc_read3(dsp, d);
                let newsr = dsp_sub56(&source, &mut dest);
                acc_write3(dsp, d, dest);
                emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
                dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
                dsp.registers[DSP_REG_SR] |= u32::from(newsr);
            }
            5 => {
                // CMP S, D
                let source = word24_to_56(src_val);
                let mut dest = acc_read3(dsp, d);
                let mut newsr = dsp_sub56(&source, &mut dest);
                newsr |= emu_sm_sat3(dsp, &mut dest, false);
                emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
                dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
                dsp.registers[DSP_REG_SR] |= u32::from(newsr);
            }
            6 => {
                // AND S, D
                let reg = DSP_REG_A1 + d;
                dsp.registers[reg] &= src_val;
                emu_sr_nz24(dsp, dsp.registers[reg]);
            }
            _ => {
                // CMPM S, D
                let mut source = word24_to_56(src_val);
                let mut dest = acc_read3(dsp, d);
                dsp_abs56(&mut dest);
                dsp_abs56(&mut source);
                let mut newsr = dsp_sub56(&source, &mut dest);
                newsr |= emu_sm_sat3(dsp, &mut dest, false);
                emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
                dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
                dsp.registers[DSP_REG_SR] |= u32::from(newsr);
            }
        }
        return;
    }

    let d = ((op >> 3) & 1) as usize;
    let s = d ^ 1;
    match op {
        0x00 => {} // MOVE (parallel move only)
        0x04 | 0x08 | 0x0C => emu_undefined(dsp),
        0x01 | 0x09 => {
            // TFR B,A / TFR A,B
            let val = acc_read3(dsp, s);
            acc_write3(dsp, d, val);
        }
        0x02 | 0x0A => {
            // ADDR B,A / ADDR A,B
            let mut dest = acc_read3(dsp, d);
            dsp_asr56(&mut dest, 1);
            let source = acc_read3(dsp, s);
            let newsr = dsp_add56(&source, &mut dest);
            acc_write3(dsp, d, dest);
            emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
            dsp.registers[DSP_REG_SR] |= u32::from(newsr);
        }
        0x03 | 0x0B => {
            // TST A / TST B
            emu_acc_eunz(dsp, d);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - (1 << DSP_SR_V);
        }
        0x05 | 0x0D => {
            // CMP B,A / CMP A,B
            let mut dest = acc_read3(dsp, d);
            let source = acc_read3(dsp, s);
            let mut newsr = dsp_sub56(&source, &mut dest);
            newsr |= emu_sm_sat3(dsp, &mut dest, false);
            emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
            dsp.registers[DSP_REG_SR] |= u32::from(newsr);
        }
        0x06 | 0x0E => {
            // SUBR B,A / SUBR A,B
            let mut dest = acc_read3(dsp, d);
            dsp_asr56(&mut dest, 1);
            let source = acc_read3(dsp, s);
            let newsr = dsp_sub56(&source, &mut dest);
            acc_write3(dsp, d, dest);
            emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
            dsp.registers[DSP_REG_SR] |= u32::from(newsr);
        }
        0x07 | 0x0F => {
            // CMPM B,A / CMPM A,B
            let mut dest = acc_read3(dsp, d);
            let mut source = acc_read3(dsp, s);
            dsp_abs56(&mut dest);
            dsp_abs56(&mut source);
            let mut newsr = dsp_sub56(&source, &mut dest);
            newsr |= emu_sm_sat3(dsp, &mut dest, false);
            emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
            dsp.registers[DSP_REG_SR] |= u32::from(newsr);
        }
        0x10 | 0x18 => {
            // ADD B,A / ADD A,B
            let mut dest = acc_read3(dsp, d);
            let source = acc_read3(dsp, s);
            let newsr = dsp_add56(&source, &mut dest);
            acc_write3(dsp, d, dest);
            emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
            dsp.registers[DSP_REG_SR] |= u32::from(newsr);
        }
        0x11 | 0x19 => {
            // RND A / RND B
            let mut dest = acc_read3(dsp, d);
            let newsr = dsp_rnd56(dsp, &mut dest);
            acc_write3(dsp, d, dest);
            emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - (1 << DSP_SR_V);
            dsp.registers[DSP_REG_SR] |= u32::from(newsr) & ((1 << DSP_SR_V) | (1 << DSP_SR_L));
        }
        0x12 | 0x1A => {
            // ADDL B,A / ADDL A,B
            let mut dest = acc_read3(dsp, d);
            let mut newsr = dsp_asl56(&mut dest, 1) & !(1 << DSP_SR_C);
            let source = acc_read3(dsp, s);
            newsr |= dsp_add56(&source, &mut dest);
            acc_write3(dsp, d, dest);
            emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
            dsp.registers[DSP_REG_SR] |= u32::from(newsr);
        }
        0x13 | 0x1B => {
            // CLR A / CLR B
            acc_write3(dsp, d, [0, 0, 0]);
            dsp.registers[DSP_REG_SR] &=
                bitmask(16) - ((1 << DSP_SR_E) | (1 << DSP_SR_N) | (1 << DSP_SR_V));
            dsp.registers[DSP_REG_SR] |= (1 << DSP_SR_U) | (1 << DSP_SR_Z);
        }
        0x14 | 0x1C => {
            // SUB B,A / SUB A,B
            let mut dest = acc_read3(dsp, d);
            let source = acc_read3(dsp, s);
            let newsr = dsp_sub56(&source, &mut dest);
            acc_write3(dsp, d, dest);
            emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
            dsp.registers[DSP_REG_SR] |= u32::from(newsr);
        }
        0x15 => {
            // MAXM A, B
            let mut dest = acc_read3(dsp, 1);
            let mut source = acc_read3(dsp, 0);
            dsp_abs56(&mut dest);
            dsp_abs56(&mut source);
            dsp_sub56(&source, &mut dest);
            let pass = (dest[0] & (1 << 7)) != 0 || (dest[0] == 0 && dest[1] == 0 && dest[2] == 0);
            if pass {
                let a = acc_read3(dsp, 0);
                acc_write3(dsp, 1, a);
            }
            dsp.registers[DSP_REG_SR] &= bitmask(16) - (1 << DSP_SR_C);
            dsp.registers[DSP_REG_SR] |= u32::from(!pass) << DSP_SR_C;
        }
        0x1D => {
            // MAX A, B
            let mut dest = acc_read3(dsp, 1);
            let source = acc_read3(dsp, 0);
            dsp_sub56(&source, &mut dest);
            let pass = (dest[0] & (1 << 7)) != 0 || (dest[0] == 0 && dest[1] == 0 && dest[2] == 0);
            if pass {
                let a = acc_read3(dsp, 0);
                acc_write3(dsp, 1, a);
            }
            dsp.registers[DSP_REG_SR] &= bitmask(16) - (1 << DSP_SR_C);
            dsp.registers[DSP_REG_SR] |= u32::from(!pass) << DSP_SR_C;
        }
        0x16 | 0x1E => {
            // SUBL B,A / SUBL A,B
            let mut dest = acc_read3(dsp, d);
            let mut newsr = dsp_asl56(&mut dest, 1) & !(1 << DSP_SR_C);
            let source = acc_read3(dsp, s);
            newsr |= dsp_sub56(&source, &mut dest);
            acc_write3(dsp, d, dest);
            emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
            dsp.registers[DSP_REG_SR] |= u32::from(newsr);
        }
        0x17 | 0x1F => {
            // NOT A / NOT B
            let reg = DSP_REG_A1 + d;
            dsp.registers[reg] = (!dsp.registers[reg]) & bitmask(24);
            emu_sr_nz24(dsp, dsp.registers[reg]);
        }
        0x20 | 0x28 | 0x30 | 0x38 => {
            // ADD X/Y, A/B
            let source = if op < 0x30 {
                xy_pair_to_56(dsp, DSP_REG_X1, DSP_REG_X0)
            } else {
                xy_pair_to_56(dsp, DSP_REG_Y1, DSP_REG_Y0)
            };
            let mut dest = acc_read3(dsp, d);
            let newsr = dsp_add56(&source, &mut dest);
            acc_write3(dsp, d, dest);
            emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
            dsp.registers[DSP_REG_SR] |= u32::from(newsr);
        }
        0x21 | 0x29 | 0x31 | 0x39 => {
            // ADC X/Y, A/B
            let curcarry = (dsp.registers[DSP_REG_SR] >> DSP_SR_C) & 1;
            let source = if op < 0x30 {
                xy_pair_to_56(dsp, DSP_REG_X1, DSP_REG_X0)
            } else {
                xy_pair_to_56(dsp, DSP_REG_Y1, DSP_REG_Y0)
            };
            let mut dest = acc_read3(dsp, d);
            let mut newsr = dsp_add56(&source, &mut dest);
            if curcarry != 0 {
                newsr |= dsp_add56(&[0, 0, 1], &mut dest);
            }
            acc_write3(dsp, d, dest);
            emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
            dsp.registers[DSP_REG_SR] |= u32::from(newsr);
        }
        0x22 | 0x2A => {
            // ASR A / ASR B
            let mut dest = acc_read3(dsp, d);
            let newsr = dsp_asr56(&mut dest, 1);
            acc_write3(dsp, d, dest);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_C) | (1 << DSP_SR_V));
            dsp.registers[DSP_REG_SR] |= u32::from(newsr);
            emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
        }
        0x23 | 0x2B => {
            // LSR A / LSR B
            let reg = DSP_REG_A1 + d;
            let newcarry = dsp.registers[reg] & 1;
            dsp.registers[reg] >>= 1;
            dsp.registers[DSP_REG_SR] &= bitmask(16)
                - ((1 << DSP_SR_C) | (1 << DSP_SR_N) | (1 << DSP_SR_Z) | (1 << DSP_SR_V));
            dsp.registers[DSP_REG_SR] |= newcarry;
            dsp.registers[DSP_REG_SR] |= u32::from(dsp.registers[reg] == 0) << DSP_SR_Z;
        }
        0x24 | 0x2C | 0x34 | 0x3C => {
            // SUB X/Y, A/B
            let source = if op < 0x30 {
                xy_pair_to_56(dsp, DSP_REG_X1, DSP_REG_X0)
            } else {
                xy_pair_to_56(dsp, DSP_REG_Y1, DSP_REG_Y0)
            };
            let mut dest = acc_read3(dsp, d);
            let newsr = dsp_sub56(&source, &mut dest);
            acc_write3(dsp, d, dest);
            emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
            dsp.registers[DSP_REG_SR] |= u32::from(newsr);
        }
        0x25 | 0x2D | 0x35 | 0x3D => {
            // SBC X/Y, A/B
            let curcarry = (dsp.registers[DSP_REG_SR] >> DSP_SR_C) & 1;
            let source = if op < 0x30 {
                xy_pair_to_56(dsp, DSP_REG_X1, DSP_REG_X0)
            } else {
                xy_pair_to_56(dsp, DSP_REG_Y1, DSP_REG_Y0)
            };
            let mut dest = acc_read3(dsp, d);
            let mut newsr = dsp_sub56(&source, &mut dest);
            if curcarry != 0 {
                newsr |= dsp_sub56(&[0, 0, 1], &mut dest);
            }
            acc_write3(dsp, d, dest);
            emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
            dsp.registers[DSP_REG_SR] |= u32::from(newsr);
        }
        0x26 | 0x2E => {
            // ABS A / ABS B
            let mut dest = acc_read3(dsp, d);
            let overflowed = u32::from(dest[2] == 0 && dest[1] == 0 && dest[0] == 0x80);
            dsp_abs56(&mut dest);
            acc_write3(dsp, d, dest);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - (1 << DSP_SR_V);
            dsp.registers[DSP_REG_SR] |= (overflowed << DSP_SR_L) | (overflowed << DSP_SR_V);
            emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
        }
        0x27 | 0x2F => {
            // ROR A / ROR B (rotate through C)
            let reg = DSP_REG_A1 + d;
            let newcarry = dsp.registers[reg] & 1;
            let old_c = (dsp.registers[DSP_REG_SR] >> DSP_SR_C) & 1;
            dsp.registers[reg] = (dsp.registers[reg] >> 1) | (old_c << 23);
            dsp.registers[DSP_REG_SR] &= bitmask(16)
                - ((1 << DSP_SR_C) | (1 << DSP_SR_N) | (1 << DSP_SR_Z) | (1 << DSP_SR_V));
            dsp.registers[DSP_REG_SR] |= newcarry;
            dsp.registers[DSP_REG_SR] |= ((dsp.registers[reg] >> 23) & 1) << DSP_SR_N;
            dsp.registers[DSP_REG_SR] |= u32::from(dsp.registers[reg] == 0) << DSP_SR_Z;
        }
        0x32 | 0x3A => {
            // ASL A / ASL B
            let mut dest = acc_read3(dsp, d);
            let newsr = dsp_asl56(&mut dest, 1);
            acc_write3(dsp, d, dest);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_C) | (1 << DSP_SR_V));
            dsp.registers[DSP_REG_SR] |= u32::from(newsr);
            emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
        }
        0x33 | 0x3B => {
            // LSL A / LSL B
            let reg = DSP_REG_A1 + d;
            let newcarry = (dsp.registers[reg] >> 23) & 1;
            dsp.registers[reg] = (dsp.registers[reg] << 1) & bitmask(24);
            dsp.registers[DSP_REG_SR] &= bitmask(16)
                - ((1 << DSP_SR_C) | (1 << DSP_SR_N) | (1 << DSP_SR_Z) | (1 << DSP_SR_V));
            dsp.registers[DSP_REG_SR] |= newcarry;
            dsp.registers[DSP_REG_SR] |= ((dsp.registers[reg] >> 23) & 1) << DSP_SR_N;
            dsp.registers[DSP_REG_SR] |= u32::from(dsp.registers[reg] == 0) << DSP_SR_Z;
        }
        0x36 | 0x3E => {
            // NEG A / NEG B
            let source = acc_read3(dsp, d);
            let overflowed = u32::from(source[2] == 0 && source[1] == 0 && source[0] == 0x80);
            let mut dest = [0u32; 3];
            dsp_sub56(&source, &mut dest);
            acc_write3(dsp, d, dest);
            dsp.registers[DSP_REG_SR] &= bitmask(16) - (1 << DSP_SR_V);
            dsp.registers[DSP_REG_SR] |= (overflowed << DSP_SR_L) | (overflowed << DSP_SR_V);
            emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
        }
        0x37 | 0x3F => {
            // ROL A / ROL B (rotate through C)
            let reg = DSP_REG_A1 + d;
            let newcarry = (dsp.registers[reg] >> 23) & 1;
            let old_c = (dsp.registers[DSP_REG_SR] >> DSP_SR_C) & 1;
            dsp.registers[reg] = ((dsp.registers[reg] << 1) | old_c) & bitmask(24);
            dsp.registers[DSP_REG_SR] &= bitmask(16)
                - ((1 << DSP_SR_C) | (1 << DSP_SR_N) | (1 << DSP_SR_Z) | (1 << DSP_SR_V));
            dsp.registers[DSP_REG_SR] |= newcarry;
            dsp.registers[DSP_REG_SR] |= ((dsp.registers[reg] >> 23) & 1) << DSP_SR_N;
            dsp.registers[DSP_REG_SR] |= u32::from(dsp.registers[reg] == 0) << DSP_SR_Z;
        }
        _ => unreachable!(),
    }
}

// Parallel moves.

/// Updates the sticky scaling bit `S` (`SR` bit 7) on each accumulator bus read.
fn emu_s_bit(dsp: &mut DspCore, reg: usize) {
    let scaling = (dsp.registers[DSP_REG_SR] >> DSP_SR_S0) & bitmask(2);
    let a1 = dsp.registers[DSP_REG_A1 + reg];
    let b = match scaling {
        0 => (a1 >> 22) ^ (a1 >> 21),
        1 => (a1 >> 23) ^ (a1 >> 22),
        2 => (a1 >> 21) ^ (a1 >> 20),
        _ => return,
    };
    dsp.registers[DSP_REG_SR] |= (b & 1) << DSP_SR_S;
}

/// Returns the scaled low 24-bit word of accumulator `reg` (`0` = A, `1` = B) for `L:` moves.
fn emu_pm_read_accu_lo(dsp: &DspCore, reg: usize) -> u32 {
    let scaling = (dsp.registers[DSP_REG_SR] >> DSP_SR_S0) & bitmask(2);
    let a0 = dsp.registers[DSP_REG_A0 + reg];
    let a1 = dsp.registers[DSP_REG_A1 + reg];
    match scaling {
        1 => ((a1 & 1) << 23) | (a0 >> 1),
        2 => (a0 << 1) & bitmask(24),
        _ => a0,
    }
}

/// Reads accumulator `numreg` (`DSP_REG_A` / `DSP_REG_B`, or `0`/`1`) as a scaled and limited
/// 24-bit word, returning `(value, was_limited)` and updating `SR.S` and `SR.L`.
pub fn pm_read_accu24(dsp: &mut DspCore, numreg: usize) -> (u32, bool) {
    let scaling = (dsp.registers[DSP_REG_SR] >> DSP_SR_S0) & bitmask(2);
    let reg = numreg & 1;
    emu_s_bit(dsp, reg);

    let a2 = dsp.registers[DSP_REG_A2 + reg];
    let mut value = (a2 << 24).wrapping_add(dsp.registers[DSP_REG_A1 + reg]);

    match scaling {
        1 => value >>= 1,
        2 => {
            value <<= 1;
            value |= (dsp.registers[DSP_REG_A0 + reg] >> 23) & 1;
        }
        _ => {}
    }

    value &= bitmask(24);

    if a2 == 0 && value <= 0x7F_FFFF {
        return (value, false);
    }
    if a2 == 0xFF && value >= 0x80_0000 {
        return (value, false);
    }

    dsp.registers[DSP_REG_SR] |= 1 << DSP_SR_L;
    if (a2 & (1 << 7)) != 0 { (0x80_0000, true) } else { (0x7F_FFFF, true) }
}

/// Executes a parallel-move instruction (`cur_inst >= 0x100000`).
pub fn execute_parallel(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    match (dsp.cur_inst >> 20) & bitmask(4) {
        0 => emu_pm_0(dsp, periph),
        1 => emu_pm_1(dsp, periph),
        2 => emu_pm_2(dsp),
        3 => emu_pm_3(dsp),
        4 => emu_pm_4(dsp, periph),
        5..=7 => emu_pm_5(dsp, periph),
        _ => emu_pm_8(dsp, periph),
    }
}

fn emu_pm_0(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    let memspace = (dsp.cur_inst >> 15) & 1;
    let numreg = ((dsp.cur_inst >> 16) & 1) as usize;
    let (addr, _) = emu_calc_ea(dsp, (dsp.cur_inst >> 8) & bitmask(6));

    let (save_accu, _) = pm_read_accu24(dsp, numreg);
    let save_xy0 = dsp.registers[DSP_REG_X0 + ((memspace as usize) << 1)];

    let alu = (dsp.cur_inst & 0xFF) as u8;
    execute_alu_op(dsp, alu);
    alu_sm(dsp, alu);

    dsp.write_memory(memspace, addr, save_accu, periph);
    acc_write3(dsp, numreg, word24_to_56(save_xy0));
}

fn emu_pm_1(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    let ea_bits = (dsp.cur_inst >> 8) & bitmask(6);
    let (xy_addr, is_imm) = emu_calc_ea(dsp, ea_bits);
    let memspace = (dsp.cur_inst >> 14) & 1;

    let numreg1 = if memspace != 0 {
        match (dsp.cur_inst >> 16) & bitmask(2) {
            0 => DSP_REG_Y0,
            1 => DSP_REG_Y1,
            2 => DSP_REG_A,
            _ => DSP_REG_B,
        }
    } else {
        match (dsp.cur_inst >> 18) & bitmask(2) {
            0 => DSP_REG_X0,
            1 => DSP_REG_X1,
            2 => DSP_REG_A,
            _ => DSP_REG_B,
        }
    };

    let save_1 = if (dsp.cur_inst & (1 << 15)) != 0 {
        if is_imm { xy_addr } else { dsp.read_memory(memspace, xy_addr, periph) }
    } else if numreg1 == DSP_REG_A || numreg1 == DSP_REG_B {
        pm_read_accu24(dsp, numreg1).0
    } else {
        dsp.registers[numreg1]
    };

    let src2 = if memspace != 0 {
        DSP_REG_A + (((dsp.cur_inst >> 19) & 1) as usize)
    } else {
        DSP_REG_A + (((dsp.cur_inst >> 17) & 1) as usize)
    };
    let (save_2, _) = pm_read_accu24(dsp, src2);

    let alu = (dsp.cur_inst & 0xFF) as u8;
    execute_alu_op(dsp, alu);
    alu_sm(dsp, alu);

    if (dsp.cur_inst & (1 << 15)) != 0 {
        if numreg1 == DSP_REG_A {
            acc_write3(dsp, 0, word24_to_56(save_1));
        } else if numreg1 == DSP_REG_B {
            acc_write3(dsp, 1, word24_to_56(save_1));
        } else {
            dsp.registers[numreg1] = save_1;
        }
    } else {
        dsp.write_memory(memspace, xy_addr, save_1, periph);
    }

    let dst2 = if memspace != 0 {
        DSP_REG_X0 + (((dsp.cur_inst >> 18) & 1) as usize)
    } else {
        DSP_REG_Y0 + (((dsp.cur_inst >> 16) & 1) as usize)
    };
    dsp.registers[dst2] = save_2;
}

fn emu_pm_2(dsp: &mut DspCore) {
    if (dsp.cur_inst & 0xFF_FF00) == 0x20_0000 {
        let alu = (dsp.cur_inst & 0xFF) as u8;
        execute_alu_op(dsp, alu);
        alu_sm(dsp, alu);
        return;
    }

    if (dsp.cur_inst & 0xFF_E000) == 0x20_4000 {
        let _ = emu_calc_ea(dsp, (dsp.cur_inst >> 8) & bitmask(5));
        let alu = (dsp.cur_inst & 0xFF) as u8;
        execute_alu_op(dsp, alu);
        alu_sm(dsp, alu);
        return;
    }

    if (dsp.cur_inst & 0xFF_E000) == 0x20_2000 {
        emu_ifcc(dsp);
        return;
    }

    if (dsp.cur_inst & 0xFC_0000) == 0x20_0000 {
        emu_pm_2_2(dsp);
        return;
    }

    emu_pm_3(dsp);
}

fn emu_ifcc(dsp: &mut DspCore) {
    if !calc_cc(dsp, (dsp.cur_inst >> 8) & bitmask(4)) {
        return;
    }
    let ccr = dsp.registers[DSP_REG_SR] & bitmask(8);
    let alu = (dsp.cur_inst & 0xFF) as u8;
    execute_alu_op(dsp, alu);
    alu_sm(dsp, alu);
    if (dsp.cur_inst & (1 << 12)) == 0 {
        dsp.registers[DSP_REG_SR] = (dsp.registers[DSP_REG_SR] & !bitmask(8)) | ccr;
    }
}

fn emu_pm_2_2(dsp: &mut DspCore) {
    let srcreg = ((dsp.cur_inst >> 13) & bitmask(5)) as usize;
    let dstreg = ((dsp.cur_inst >> 8) & bitmask(5)) as usize;

    let save_reg = if srcreg == DSP_REG_A || srcreg == DSP_REG_B {
        pm_read_accu24(dsp, srcreg).0
    } else {
        dsp.registers[srcreg]
    };

    let alu = (dsp.cur_inst & 0xFF) as u8;
    execute_alu_op(dsp, alu);
    alu_sm(dsp, alu);

    if dstreg == DSP_REG_A {
        acc_write3(dsp, 0, word24_to_56(save_reg));
    } else if dstreg == DSP_REG_B {
        acc_write3(dsp, 1, word24_to_56(save_reg));
    } else {
        dsp.registers[dstreg] = save_reg & bitmask(REGISTERS_MASK[dstreg]);
    }
}

fn emu_pm_3(dsp: &mut DspCore) {
    let alu = (dsp.cur_inst & 0xFF) as u8;
    execute_alu_op(dsp, alu);
    alu_sm(dsp, alu);

    let dstreg = ((dsp.cur_inst >> 16) & bitmask(5)) as usize;
    let mut srcvalue = (dsp.cur_inst >> 8) & bitmask(8);

    if matches!(dstreg, DSP_REG_X0 | DSP_REG_X1 | DSP_REG_Y0 | DSP_REG_Y1 | DSP_REG_A | DSP_REG_B) {
        srcvalue <<= 16;
    }

    if dstreg == DSP_REG_A {
        acc_write3(dsp, 0, word24_to_56(srcvalue));
    } else if dstreg == DSP_REG_B {
        acc_write3(dsp, 1, word24_to_56(srcvalue));
    } else {
        dsp.registers[dstreg] = srcvalue & bitmask(REGISTERS_MASK[dstreg]);
    }
}

fn emu_pm_4(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    if (dsp.cur_inst & 0xF4_0000) == 0x40_0000 {
        emu_pm_4x(dsp, periph);
    } else {
        emu_pm_5(dsp, periph);
    }
}

fn emu_pm_4x(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    let value = (dsp.cur_inst >> 8) & bitmask(6);
    let l_addr = if (dsp.cur_inst & (1 << 14)) != 0 { emu_calc_ea(dsp, value).0 } else { value };

    let numreg = ((dsp.cur_inst >> 16) & bitmask(2)) | ((dsp.cur_inst >> 17) & (1 << 2));

    let (save_lx, save_ly) = if (dsp.cur_inst & (1 << 15)) != 0 {
        (dsp.read_memory(DSP_SPACE_X, l_addr, periph), dsp.read_memory(DSP_SPACE_Y, l_addr, periph))
    } else {
        match numreg {
            0 => {
                emu_s_bit(dsp, 0);
                (dsp.registers[DSP_REG_A1], dsp.registers[DSP_REG_A0])
            }
            1 => {
                emu_s_bit(dsp, 1);
                (dsp.registers[DSP_REG_B1], dsp.registers[DSP_REG_B0])
            }
            2 => (dsp.registers[DSP_REG_X1], dsp.registers[DSP_REG_X0]),
            3 => (dsp.registers[DSP_REG_Y1], dsp.registers[DSP_REG_Y0]),
            4 => {
                let (lx, limited) = pm_read_accu24(dsp, DSP_REG_A);
                let ly = if limited {
                    if (lx & (1 << 23)) != 0 { 0 } else { 0xFF_FFFF }
                } else {
                    emu_pm_read_accu_lo(dsp, 0)
                };
                (lx, ly)
            }
            5 => {
                let (lx, limited) = pm_read_accu24(dsp, DSP_REG_B);
                let ly = if limited {
                    if (lx & (1 << 23)) != 0 { 0 } else { 0xFF_FFFF }
                } else {
                    emu_pm_read_accu_lo(dsp, 1)
                };
                (lx, ly)
            }
            6 => (pm_read_accu24(dsp, DSP_REG_A).0, pm_read_accu24(dsp, DSP_REG_B).0),
            _ => (pm_read_accu24(dsp, DSP_REG_B).0, pm_read_accu24(dsp, DSP_REG_A).0),
        }
    };

    let alu = (dsp.cur_inst & 0xFF) as u8;
    execute_alu_op(dsp, alu);
    alu_sm(dsp, alu);

    if (dsp.cur_inst & (1 << 15)) != 0 {
        match numreg {
            0 => {
                dsp.registers[DSP_REG_A1] = save_lx;
                dsp.registers[DSP_REG_A0] = save_ly;
            }
            1 => {
                dsp.registers[DSP_REG_B1] = save_lx;
                dsp.registers[DSP_REG_B0] = save_ly;
            }
            2 => {
                dsp.registers[DSP_REG_X1] = save_lx;
                dsp.registers[DSP_REG_X0] = save_ly;
            }
            3 => {
                dsp.registers[DSP_REG_Y1] = save_lx;
                dsp.registers[DSP_REG_Y0] = save_ly;
            }
            4 => {
                dsp.registers[DSP_REG_A0] = save_ly;
                dsp.registers[DSP_REG_A1] = save_lx;
                dsp.registers[DSP_REG_A2] = if (save_lx & (1 << 23)) != 0 { 0xFF } else { 0 };
            }
            5 => {
                dsp.registers[DSP_REG_B0] = save_ly;
                dsp.registers[DSP_REG_B1] = save_lx;
                dsp.registers[DSP_REG_B2] = if (save_lx & (1 << 23)) != 0 { 0xFF } else { 0 };
            }
            6 => {
                acc_write3(dsp, 0, word24_to_56(save_lx));
                acc_write3(dsp, 1, word24_to_56(save_ly));
            }
            _ => {
                acc_write3(dsp, 1, word24_to_56(save_lx));
                acc_write3(dsp, 0, word24_to_56(save_ly));
            }
        }
    } else {
        dsp.write_memory(DSP_SPACE_X, l_addr, save_lx, periph);
        dsp.write_memory(DSP_SPACE_Y, l_addr, save_ly, periph);
    }
}

fn emu_pm_5(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    let ea_bits = (dsp.cur_inst >> 8) & bitmask(6);
    let (xy_addr, is_imm) =
        if (dsp.cur_inst & (1 << 14)) != 0 { emu_calc_ea(dsp, ea_bits) } else { (ea_bits, false) };

    let memspace = (dsp.cur_inst >> 19) & 1;
    let numreg =
        (((dsp.cur_inst >> 16) & bitmask(3)) | ((dsp.cur_inst >> 17) & (bitmask(2) << 3))) as usize;

    let value = if (dsp.cur_inst & (1 << 15)) != 0 {
        if is_imm { xy_addr } else { dsp.read_memory(memspace, xy_addr, periph) }
    } else if numreg == DSP_REG_A || numreg == DSP_REG_B {
        pm_read_accu24(dsp, numreg).0
    } else {
        dsp.registers[numreg]
    };

    let alu = (dsp.cur_inst & 0xFF) as u8;
    execute_alu_op(dsp, alu);
    alu_sm(dsp, alu);

    if (dsp.cur_inst & (1 << 15)) != 0 {
        if numreg == DSP_REG_A {
            acc_write3(dsp, 0, word24_to_56(value));
        } else if numreg == DSP_REG_B {
            acc_write3(dsp, 1, word24_to_56(value));
        } else {
            dsp.registers[numreg] = value & bitmask(REGISTERS_MASK[numreg]);
        }
    } else {
        dsp.write_memory(memspace, xy_addr, value, periph);
    }
}

fn emu_pm_8(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    let mut ea1 = (dsp.cur_inst >> 8) & bitmask(5);
    if (ea1 >> 3) == 0 {
        ea1 |= 1 << 5;
    }
    let mut ea2 = ((dsp.cur_inst >> 13) & bitmask(2)) | ((dsp.cur_inst >> 17) & (bitmask(2) << 3));
    if (ea1 & (1 << 2)) == 0 {
        ea2 |= 1 << 2;
    }
    if (ea2 >> 3) == 0 {
        ea2 |= 1 << 5;
    }

    let (x_addr, _) = emu_calc_ea(dsp, ea1);
    let (y_addr, _) = emu_calc_ea(dsp, ea2);

    let numreg1 = match (dsp.cur_inst >> 18) & bitmask(2) {
        0 => DSP_REG_X0,
        1 => DSP_REG_X1,
        2 => DSP_REG_A,
        _ => DSP_REG_B,
    };
    let numreg2 = match (dsp.cur_inst >> 16) & bitmask(2) {
        0 => DSP_REG_Y0,
        1 => DSP_REG_Y1,
        2 => DSP_REG_A,
        _ => DSP_REG_B,
    };

    let save_reg1 = if (dsp.cur_inst & (1 << 15)) != 0 {
        dsp.read_memory(DSP_SPACE_X, x_addr, periph)
    } else if numreg1 == DSP_REG_A || numreg1 == DSP_REG_B {
        pm_read_accu24(dsp, numreg1).0
    } else {
        dsp.registers[numreg1]
    };

    let save_reg2 = if (dsp.cur_inst & (1 << 22)) != 0 {
        dsp.read_memory(DSP_SPACE_Y, y_addr, periph)
    } else if numreg2 == DSP_REG_A || numreg2 == DSP_REG_B {
        pm_read_accu24(dsp, numreg2).0
    } else {
        dsp.registers[numreg2]
    };

    let alu = (dsp.cur_inst & 0xFF) as u8;
    execute_alu_op(dsp, alu);
    alu_sm(dsp, alu);

    if (dsp.cur_inst & (1 << 15)) != 0 {
        if numreg1 == DSP_REG_A {
            acc_write3(dsp, 0, word24_to_56(save_reg1));
        } else if numreg1 == DSP_REG_B {
            acc_write3(dsp, 1, word24_to_56(save_reg1));
        } else {
            dsp.registers[numreg1] = save_reg1;
        }
    } else {
        dsp.write_memory(DSP_SPACE_X, x_addr, save_reg1, periph);
    }

    if (dsp.cur_inst & (1 << 22)) != 0 {
        if numreg2 == DSP_REG_A {
            acc_write3(dsp, 0, word24_to_56(save_reg2));
        } else if numreg2 == DSP_REG_B {
            acc_write3(dsp, 1, word24_to_56(save_reg2));
        } else {
            dsp.registers[numreg2] = save_reg2;
        }
    } else {
        dsp.write_memory(DSP_SPACE_Y, y_addr, save_reg2, periph);
    }
}

// Non-parallel instructions.

fn emu_add_x(dsp: &mut DspCore, x: u32, d: usize) {
    let mut dest = acc_read3(dsp, d);
    let source = word24_to_56(x);
    let newsr = dsp_add56(&source, &mut dest);
    acc_write3(dsp, d, dest);
    emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
    dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
    dsp.registers[DSP_REG_SR] |= u32::from(newsr);
    emu_sm_acc(dsp, d, false);
}

fn emu_add_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xx = (dsp.cur_inst >> 8) & bitmask(6);
    let d = ((dsp.cur_inst >> 3) & 1) as usize;
    emu_add_x(dsp, xx, d);
}

fn emu_add_long(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xxxx = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;
    let d = ((dsp.cur_inst >> 3) & 1) as usize;
    emu_add_x(dsp, xxxx, d);
}

fn emu_and_x(dsp: &mut DspCore, x: u32, d: usize) {
    let dstreg = DSP_REG_A1 + d;
    dsp.registers[dstreg] &= x;
    emu_sr_nz24(dsp, dsp.registers[dstreg]);
}

fn emu_and_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    emu_and_x(dsp, (dsp.cur_inst >> 8) & bitmask(6), ((dsp.cur_inst >> 3) & 1) as usize);
}

fn emu_and_long(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xxxx = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;
    emu_and_x(dsp, xxxx, ((dsp.cur_inst >> 3) & 1) as usize);
}

fn emu_andi(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let value = (dsp.cur_inst >> 8) & bitmask(8);
    match dsp.cur_inst & bitmask(2) {
        0 => dsp.registers[DSP_REG_SR] &= (value << 8) | bitmask(8),
        1 => dsp.registers[DSP_REG_SR] &= (bitmask(8) << 8) | value,
        2 => dsp.registers[DSP_REG_OMR] &= value,
        _ => {}
    }
}

fn emu_asl_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let s = ((dsp.cur_inst >> 7) & 1) as usize;
    let d = (dsp.cur_inst & 1) as usize;
    let ii = (dsp.cur_inst >> 1) & bitmask(6);
    let mut dest = acc_read3(dsp, s);
    let newsr = dsp_asl56(&mut dest, ii);
    acc_write3(dsp, d, dest);
    dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_C) | (1 << DSP_SR_V));
    dsp.registers[DSP_REG_SR] |= u32::from(newsr);
    emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
    emu_sm_acc(dsp, d, false);
}

fn emu_asr_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let s = ((dsp.cur_inst >> 7) & 1) as usize;
    let d = (dsp.cur_inst & 1) as usize;
    let ii = (dsp.cur_inst >> 1) & bitmask(6);
    let mut dest = acc_read3(dsp, s);
    let newsr = dsp_asr56(&mut dest, ii);
    acc_write3(dsp, d, dest);
    dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_C) | (1 << DSP_SR_V));
    dsp.registers[DSP_REG_SR] |= u32::from(newsr);
    emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
    emu_sm_acc(dsp, d, false);
}

fn emu_asx_reg(dsp: &mut DspCore, left: bool) {
    let s = ((dsp.cur_inst >> 4) & 1) as usize;
    let d = (dsp.cur_inst & 1) as usize;
    let n = dsp.registers[SSS_REG[((dsp.cur_inst >> 1) & 7) as usize]] & bitmask(6);
    let mut dest = acc_read3(dsp, s);
    let newsr = if left { dsp_asl56(&mut dest, n) } else { dsp_asr56(&mut dest, n) };
    acc_write3(dsp, d, dest);
    dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_C) | (1 << DSP_SR_V));
    dsp.registers[DSP_REG_SR] |= u32::from(newsr);
    emu_acc_eunz(dsp, d);
    emu_sm_acc(dsp, d, false);
}

fn emu_asl_reg(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    emu_asx_reg(dsp, true);
}

fn emu_asr_reg(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    emu_asx_reg(dsp, false);
}

fn emu_bcc_long(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xxxx = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;
    if calc_cc(dsp, dsp.cur_inst & bitmask(4)) {
        dsp.pc = dsp.pc.wrapping_add(xxxx) & bitmask(24);
        dsp.cur_inst_len = 0;
    }
}

fn emu_bcc_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xxx = (dsp.cur_inst & bitmask(5)) + ((dsp.cur_inst & (bitmask(4) << 6)) >> 1);
    if calc_cc(dsp, (dsp.cur_inst >> 12) & bitmask(4)) {
        dsp.pc = dsp.pc.wrapping_add(dsp_signextend(9, xxx)) & bitmask(24);
        dsp.cur_inst_len = 0;
    }
}

fn emu_branch_to(dsp: &mut DspCore, target: u32, sub: bool) {
    if sub {
        if dsp.interrupt_state != DSP_INTERRUPT_LONG {
            dsp.stack_push(dsp.pc.wrapping_add(dsp.cur_inst_len), dsp.registers[DSP_REG_SR], false);
        } else {
            dsp.interrupt_state = DSP_INTERRUPT_DISABLED;
        }
    }
    dsp.pc = target;
    dsp.cur_inst_len = 0;
}

fn emu_rn_target(dsp: &DspCore) -> u32 {
    let rn = dsp.registers[DSP_REG_R0 + (((dsp.cur_inst >> 8) & bitmask(3)) as usize)];
    dsp.pc.wrapping_add(rn) & bitmask(16)
}

fn emu_bcc_rn(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    if calc_cc(dsp, dsp.cur_inst & bitmask(4)) {
        let target = emu_rn_target(dsp);
        emu_branch_to(dsp, target, false);
    }
}

fn emu_bra_long(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xxxx = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;
    dsp.pc = dsp.pc.wrapping_add(xxxx) & bitmask(24);
    dsp.cur_inst_len = 0;
}

fn emu_bra_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xxx = (dsp.cur_inst & bitmask(5)) + ((dsp.cur_inst & (bitmask(4) << 6)) >> 1);
    dsp.pc = dsp.pc.wrapping_add(dsp_signextend(9, xxx)) & bitmask(24);
    dsp.cur_inst_len = 0;
}

fn emu_bra_rn(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let target = emu_rn_target(dsp);
    emu_branch_to(dsp, target, false);
}

fn emu_bsr_long(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xxxx = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;
    let target = dsp.pc.wrapping_add(xxxx) & bitmask(24);
    emu_branch_to(dsp, target, true);
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(4);
}

fn emu_bsr_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xxx = (dsp.cur_inst & bitmask(5)) + ((dsp.cur_inst & (bitmask(4) << 6)) >> 1);
    let target = dsp.pc.wrapping_add(dsp_signextend(9, xxx)) & bitmask(24);
    emu_branch_to(dsp, target, true);
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_bsr_rn(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let target = emu_rn_target(dsp);
    emu_branch_to(dsp, target, true);
}

fn emu_bscc_rn(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    if calc_cc(dsp, dsp.cur_inst & bitmask(4)) {
        let target = emu_rn_target(dsp);
        emu_branch_to(dsp, target, true);
    }
}

fn emu_bscc_long(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xxxx = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;
    if calc_cc(dsp, dsp.cur_inst & bitmask(4)) {
        let target = dsp.pc.wrapping_add(xxxx) & bitmask(24);
        emu_branch_to(dsp, target, true);
    }
}

fn emu_bscc_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xxx = (dsp.cur_inst & bitmask(5)) + ((dsp.cur_inst & (bitmask(4) << 6)) >> 1);
    if calc_cc(dsp, (dsp.cur_inst >> 12) & bitmask(4)) {
        let target = dsp.pc.wrapping_add(dsp_signextend(9, xxx)) & bitmask(24);
        emu_branch_to(dsp, target, true);
    }
}

fn emu_brkcc(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    if calc_cc(dsp, dsp.cur_inst & bitmask(4)) {
        let la = dsp.registers[DSP_REG_LA];
        dsp.loop_end();
        dsp.pc = la.wrapping_add(1) & bitmask(16);
        dsp.cur_inst_len = 0;
    }
}

/// Bit manipulation mode (`BCLR`, `BSET`, `BCHG`, `BTST`).
#[derive(Clone, Copy)]
enum BitOp {
    Clear,
    Set,
    Change,
    Test,
}

/// Bit operand source addressing form.
#[derive(Clone, Copy)]
enum BitForm {
    Ea,
    Aa,
    Pp,
    Qq,
    Reg,
}

fn emu_bit_op(dsp: &mut DspCore, periph: &mut dyn DspPeriph, form: BitForm, op: BitOp) {
    let f = (dsp.cur_inst >> 8) & bitmask(6);
    let memspace = (dsp.cur_inst >> 6) & 1;
    let numbit = dsp.cur_inst & bitmask(5);

    match form {
        BitForm::Reg => {
            let numreg = f as usize;
            let mut value = if numreg == DSP_REG_A || numreg == DSP_REG_B {
                pm_read_accu24(dsp, numreg).0
            } else {
                dsp.registers[numreg]
            };
            let newcarry = (value >> numbit) & 1;
            match op {
                BitOp::Clear => {
                    value &= !(1u32 << numbit);
                    dsp.write_reg(numreg, value);
                }
                BitOp::Set => {
                    value |= 1u32 << numbit;
                    dsp.write_reg(numreg, value);
                }
                BitOp::Change => {
                    value ^= 1u32 << numbit;
                    dsp.write_reg(numreg, value);
                }
                BitOp::Test => {}
            }
            if matches!(op, BitOp::Test) || numreg != DSP_REG_SR {
                dsp.registers[DSP_REG_SR] &= bitmask(16) - (1 << DSP_SR_C);
                dsp.registers[DSP_REG_SR] |= newcarry << DSP_SR_C;
            }
            dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
        }
        BitForm::Aa | BitForm::Ea | BitForm::Pp | BitForm::Qq => {
            let addr = match form {
                BitForm::Aa => f,
                BitForm::Ea => emu_calc_ea(dsp, f).0,
                BitForm::Pp => 0xFF_FFC0 + f,
                BitForm::Qq => 0xFF_FF80 + f,
                BitForm::Reg => unreachable!(),
            };
            let mut value = dsp.read_memory(memspace, addr, periph);
            let newcarry = (value >> numbit) & 1;
            match op {
                BitOp::Clear => {
                    value &= !(1u32 << numbit);
                    dsp.write_memory(memspace, addr, value, periph);
                }
                BitOp::Set => {
                    value |= 1u32 << numbit;
                    dsp.write_memory(memspace, addr, value, periph);
                }
                BitOp::Change => {
                    value ^= 1u32 << numbit;
                    dsp.write_memory(memspace, addr, value, periph);
                }
                BitOp::Test => {}
            }
            dsp.registers[DSP_REG_SR] &= bitmask(16) - (1 << DSP_SR_C);
            dsp.registers[DSP_REG_SR] |= newcarry << DSP_SR_C;
            if !matches!(form, BitForm::Qq) {
                dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
            }
        }
    }
}

fn emu_bchg_ea(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Ea, BitOp::Change);
}
fn emu_bchg_aa(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Aa, BitOp::Change);
}
fn emu_bchg_pp(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Pp, BitOp::Change);
}
fn emu_bchg_qq(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Qq, BitOp::Change);
}
fn emu_bchg_reg(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Reg, BitOp::Change);
}

fn emu_bclr_ea(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Ea, BitOp::Clear);
}
fn emu_bclr_aa(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Aa, BitOp::Clear);
}
fn emu_bclr_pp(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Pp, BitOp::Clear);
}
fn emu_bclr_qq(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Qq, BitOp::Clear);
}
fn emu_bclr_reg(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Reg, BitOp::Clear);
}

fn emu_bset_ea(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Ea, BitOp::Set);
}
fn emu_bset_aa(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Aa, BitOp::Set);
}
fn emu_bset_pp(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Pp, BitOp::Set);
}
fn emu_bset_qq(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Qq, BitOp::Set);
}
fn emu_bset_reg(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Reg, BitOp::Set);
}

fn emu_btst_ea(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Ea, BitOp::Test);
}
fn emu_btst_aa(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Aa, BitOp::Test);
}
fn emu_btst_pp(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Pp, BitOp::Test);
}
fn emu_btst_qq(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Qq, BitOp::Test);
}
fn emu_btst_reg(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_op(d, p, BitForm::Reg, BitOp::Test);
}

/// Bit-test branch/jump helper (`BRCLR`/`BRSET`/`BSCLR`/`BSSET`/`JCLR`/`JSET`/`JSCLR`/`JSSET`).
fn emu_bit_jump(
    dsp: &mut DspCore,
    periph: &mut dyn DspPeriph,
    form: BitForm,
    want_set: bool,
    rel: bool,
    sub: bool,
    extra_cycles: u16,
) {
    let xxxx = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    let f = (dsp.cur_inst >> 8) & bitmask(6);
    let space = (dsp.cur_inst >> 6) & 1;
    let numbit = dsp.cur_inst & bitmask(5);

    let value = match form {
        BitForm::Ea => {
            let (addr, _) = emu_calc_ea(dsp, f);
            dsp.read_memory(space, addr, periph)
        }
        BitForm::Aa => dsp.read_memory(space, f, periph),
        BitForm::Pp => dsp.read_memory(space, 0xFF_FFC0 + f, periph),
        BitForm::Qq => dsp.read_memory(space, 0xFF_FF80 + f, periph),
        BitForm::Reg => {
            let numreg = f as usize;
            if numreg == DSP_REG_A || numreg == DSP_REG_B {
                pm_read_accu24(dsp, numreg).0
            } else {
                dsp.registers[numreg]
            }
        }
    };

    dsp.cur_inst_len = 2;
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(extra_cycles);

    if (((value >> numbit) & 1) != 0) == want_set {
        let target = if rel { dsp.pc.wrapping_add(xxxx) & bitmask(24) } else { xxxx };
        if sub {
            dsp.stack_push(dsp.pc.wrapping_add(2), dsp.registers[DSP_REG_SR], false);
        }
        dsp.pc = target;
        dsp.cur_inst_len = 0;
    }
}

fn emu_brclr_ea(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Ea, false, true, false, 0);
}
fn emu_brclr_aa(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Aa, false, true, false, 0);
}
fn emu_brclr_pp(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Pp, false, true, false, 4);
}
fn emu_brclr_qq(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Qq, false, true, false, 0);
}
fn emu_brclr_reg(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Reg, false, true, false, 4);
}

fn emu_brset_ea(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Ea, true, true, false, 0);
}
fn emu_brset_aa(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Aa, true, true, false, 0);
}
fn emu_brset_pp(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Pp, true, true, false, 4);
}
fn emu_brset_qq(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Qq, true, true, false, 0);
}
fn emu_brset_reg(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Reg, true, true, false, 4);
}

fn emu_bsclr_ea(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Ea, false, true, true, 0);
}
fn emu_bsclr_aa(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Aa, false, true, true, 0);
}
fn emu_bsclr_pp(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Pp, false, true, true, 0);
}
fn emu_bsclr_qq(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Qq, false, true, true, 0);
}
fn emu_bsclr_reg(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Reg, false, true, true, 0);
}

fn emu_bsset_ea(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Ea, true, true, true, 0);
}
fn emu_bsset_aa(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Aa, true, true, true, 0);
}
fn emu_bsset_pp(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Pp, true, true, true, 0);
}
fn emu_bsset_qq(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Qq, true, true, true, 0);
}
fn emu_bsset_reg(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Reg, true, true, true, 0);
}

fn emu_jclr_ea(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Ea, false, false, false, 4);
}
fn emu_jclr_aa(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Aa, false, false, false, 4);
}
fn emu_jclr_pp(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Pp, false, false, false, 4);
}
fn emu_jclr_qq(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Qq, false, false, false, 0);
}
fn emu_jclr_reg(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Reg, false, false, false, 4);
}

fn emu_jset_ea(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Ea, true, false, false, 4);
}
fn emu_jset_aa(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Aa, true, false, false, 4);
}
fn emu_jset_pp(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Pp, true, false, false, 4);
}
fn emu_jset_qq(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Qq, true, false, false, 0);
}
fn emu_jset_reg(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Reg, true, false, false, 4);
}

fn emu_jsclr_ea(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Ea, false, false, true, 4);
}
fn emu_jsclr_aa(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Aa, false, false, true, 4);
}
fn emu_jsclr_pp(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Pp, false, false, true, 4);
}
fn emu_jsclr_qq(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Qq, false, false, true, 0);
}
fn emu_jsclr_reg(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Reg, false, false, true, 4);
}

fn emu_jsset_ea(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Ea, true, false, true, 4);
}
fn emu_jsset_aa(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Aa, true, false, true, 4);
}
fn emu_jsset_pp(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Pp, true, false, true, 4);
}
fn emu_jsset_qq(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Qq, true, false, true, 0);
}
fn emu_jsset_reg(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_bit_jump(d, p, BitForm::Reg, true, false, true, 4);
}

fn emu_clb(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let s = ((dsp.cur_inst >> 1) & 1) as usize;
    let d = (dsp.cur_inst & 1) as usize;
    let u = (emu_acc_get(dsp, s) as u64) & ((1u64 << 56) - 1);
    let mut r = 0i32;
    if u != 0 {
        let top = (u >> 55) & 1;
        let mut cnt = 0i32;
        for i in (0..=55).rev() {
            if ((u >> i) & 1) == top {
                cnt += 1;
            } else {
                break;
            }
        }
        r = 9 - cnt;
    }
    emu_acc_set(dsp, d, i64::from(r) << 24);
    emu_sr_nz24(dsp, (r as u32) & bitmask(24));
}

fn emu_cmp_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xx = (dsp.cur_inst >> 8) & bitmask(6);
    let d = ((dsp.cur_inst >> 3) & 1) as usize;
    let mut dest = acc_read3(dsp, d);
    let source = [0, xx, 0];
    let mut newsr = dsp_sub56(&source, &mut dest);
    newsr |= emu_sm_sat3(dsp, &mut dest, false);
    emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
    dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
    dsp.registers[DSP_REG_SR] |= u32::from(newsr);
}

fn emu_cmp_long(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xxxx = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;
    let d = ((dsp.cur_inst >> 3) & 1) as usize;
    let mut dest = acc_read3(dsp, d);
    let source = word24_to_56(xxxx);
    let mut newsr = dsp_sub56(&source, &mut dest);
    newsr |= emu_sm_sat3(dsp, &mut dest, false);
    emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
    dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
    dsp.registers[DSP_REG_SR] |= u32::from(newsr);
}

fn emu_cmpu(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let ggg = (dsp.cur_inst >> 1) & bitmask(3);
    let d = (dsp.cur_inst & 1) as usize;
    let mask48 = (1u64 << 48) - 1;
    let s1 = match ggg {
        0 => {
            let other = d ^ 1;
            (u64::from(dsp.registers[DSP_REG_A1 + other]) << 24)
                | u64::from(dsp.registers[DSP_REG_A0 + other])
        }
        4 => u64::from(dsp.registers[DSP_REG_X0]) << 24,
        5 => u64::from(dsp.registers[DSP_REG_Y0]) << 24,
        6 => u64::from(dsp.registers[DSP_REG_X1]) << 24,
        7 => u64::from(dsp.registers[DSP_REG_Y1]) << 24,
        _ => 0,
    } & mask48;
    let s2 = ((u64::from(dsp.registers[DSP_REG_A1 + d]) << 24)
        | u64::from(dsp.registers[DSP_REG_A0 + d]))
        & mask48;
    let r = s2.wrapping_sub(s1) & mask48;

    dsp.registers[DSP_REG_SR] &=
        bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C) | (1 << DSP_SR_Z) | (1 << DSP_SR_N));
    dsp.registers[DSP_REG_SR] |= u32::from(s2 < s1) << DSP_SR_C;
    dsp.registers[DSP_REG_SR] |= u32::from(r == 0) << DSP_SR_Z;
    dsp.registers[DSP_REG_SR] |= (((r >> 47) & 1) as u32) << DSP_SR_N;
}

fn emu_dec(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let d = (dsp.cur_inst & 1) as usize;
    let mut dest = acc_read3(dsp, d);
    let newsr = dsp_sub56(&[0, 0, 1], &mut dest);
    acc_write3(dsp, d, dest);
    emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
    dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
    dsp.registers[DSP_REG_SR] |= u32::from(newsr);
    emu_sm_acc(dsp, d, false);
}

fn emu_div(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let srcreg = match (dsp.cur_inst >> 4) & bitmask(2) {
        0 => DSP_REG_X0,
        1 => DSP_REG_Y0,
        2 => DSP_REG_X1,
        _ => DSP_REG_Y1,
    };
    let source = word24_to_56(dsp.registers[srcreg]);
    let d = ((dsp.cur_inst >> 3) & 1) as usize;
    let mut dest = acc_read3(dsp, d);

    let newsr = if (((dest[0] >> 7) & 1) ^ ((source[1] >> 23) & 1)) != 0 {
        let f = dsp_asl56(&mut dest, 1);
        dsp_add56(&source, &mut dest);
        f
    } else {
        let f = dsp_asl56(&mut dest, 1);
        dsp_sub56(&source, &mut dest);
        f
    };

    dest[2] |= (dsp.registers[DSP_REG_SR] >> DSP_SR_C) & 1;
    acc_write3(dsp, d, dest);

    dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_C) | (1 << DSP_SR_V));
    dsp.registers[DSP_REG_SR] |= (1 - ((dest[0] >> 7) & 1)) << DSP_SR_C;
    dsp.registers[DSP_REG_SR] |= u32::from(newsr) & ((1 << DSP_SR_L) | (1 << DSP_SR_V));
}

/// Skips a `DO` / `DOR` loop immediately when its initial loop count is zero.
fn emu_do_skip_if_zero(dsp: &mut DspCore) {
    if dsp.registers[DSP_REG_LC] != 0 {
        return;
    }
    let la = dsp.registers[DSP_REG_LA];
    dsp.loop_end();
    dsp.pc = la.wrapping_add(1);
    dsp.cur_inst_len = 0;
}

fn emu_do_aa(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    dsp.stack_push(dsp.registers[DSP_REG_LA], dsp.registers[DSP_REG_LC], false);
    dsp.registers[DSP_REG_LA] = dsp.read_memory_p(dsp.pc.wrapping_add(1)) & bitmask(16);
    dsp.cur_inst_len += 1;
    dsp.stack_push(dsp.pc.wrapping_add(dsp.cur_inst_len), dsp.registers[DSP_REG_SR], false);
    dsp.registers[DSP_REG_SR] |= 1 << DSP_SR_LF;

    let memspace = (dsp.cur_inst >> 6) & 1;
    let addr = (dsp.cur_inst >> 8) & bitmask(6);
    dsp.registers[DSP_REG_LC] = dsp.read_memory(memspace, addr, periph) & bitmask(16);

    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(4);
    emu_do_skip_if_zero(dsp);
}

fn emu_do_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    dsp.stack_push(dsp.registers[DSP_REG_LA], dsp.registers[DSP_REG_LC], false);
    dsp.registers[DSP_REG_LA] = dsp.read_memory_p(dsp.pc.wrapping_add(1)) & bitmask(16);
    dsp.cur_inst_len += 1;
    dsp.stack_push(dsp.pc.wrapping_add(dsp.cur_inst_len), dsp.registers[DSP_REG_SR], false);
    dsp.registers[DSP_REG_SR] |= 1 << DSP_SR_LF;

    dsp.registers[DSP_REG_LC] =
        ((dsp.cur_inst >> 8) & bitmask(8)) + ((dsp.cur_inst & bitmask(4)) << 8);

    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(4);
    emu_do_skip_if_zero(dsp);
}

fn emu_do_ea(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    dsp.stack_push(dsp.registers[DSP_REG_LA], dsp.registers[DSP_REG_LC], false);
    dsp.registers[DSP_REG_LA] = dsp.read_memory_p(dsp.pc.wrapping_add(1)) & bitmask(16);
    dsp.cur_inst_len += 1;
    dsp.stack_push(dsp.pc.wrapping_add(dsp.cur_inst_len), dsp.registers[DSP_REG_SR], false);
    dsp.registers[DSP_REG_SR] |= 1 << DSP_SR_LF;

    let memspace = (dsp.cur_inst >> 6) & 1;
    let (addr, _) = emu_calc_ea(dsp, (dsp.cur_inst >> 8) & bitmask(6));
    dsp.registers[DSP_REG_LC] = dsp.read_memory(memspace, addr, periph) & bitmask(16);

    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(4);
    emu_do_skip_if_zero(dsp);
}

fn emu_do_reg(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    dsp.stack_push(dsp.registers[DSP_REG_LA], dsp.registers[DSP_REG_LC], false);
    dsp.registers[DSP_REG_LA] = dsp.read_memory_p(dsp.pc.wrapping_add(1)) & bitmask(16);
    dsp.cur_inst_len += 1;

    let numreg = ((dsp.cur_inst >> 8) & bitmask(6)) as usize;
    let lc = if numreg == DSP_REG_A || numreg == DSP_REG_B {
        pm_read_accu24(dsp, numreg).0
    } else {
        dsp.registers[numreg]
    };
    dsp.registers[DSP_REG_LC] = lc & bitmask(16);

    dsp.stack_push(dsp.pc.wrapping_add(dsp.cur_inst_len), dsp.registers[DSP_REG_SR], false);
    dsp.registers[DSP_REG_SR] |= 1 << DSP_SR_LF;

    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(4);
    emu_do_skip_if_zero(dsp);
}

fn emu_dor_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xxxx = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;

    dsp.stack_push(dsp.registers[DSP_REG_LA], dsp.registers[DSP_REG_LC], false);
    dsp.registers[DSP_REG_LA] = dsp.pc.wrapping_add(xxxx) & bitmask(16);
    dsp.stack_push(dsp.pc.wrapping_add(dsp.cur_inst_len), dsp.registers[DSP_REG_SR], false);
    dsp.registers[DSP_REG_SR] |= 1 << DSP_SR_LF;

    dsp.registers[DSP_REG_LC] =
        ((dsp.cur_inst >> 8) & bitmask(8)) + ((dsp.cur_inst & bitmask(4)) << 8);

    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(4);
    emu_do_skip_if_zero(dsp);
}

fn emu_dor_reg(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xxxx = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;

    dsp.stack_push(dsp.registers[DSP_REG_LA], dsp.registers[DSP_REG_LC], false);
    dsp.registers[DSP_REG_LA] = dsp.pc.wrapping_add(xxxx) & bitmask(16);
    dsp.stack_push(dsp.pc.wrapping_add(dsp.cur_inst_len), dsp.registers[DSP_REG_SR], false);
    dsp.registers[DSP_REG_SR] |= 1 << DSP_SR_LF;

    let numreg = ((dsp.cur_inst >> 8) & bitmask(6)) as usize;
    let lc = if numreg == DSP_REG_A || numreg == DSP_REG_B {
        pm_read_accu24(dsp, numreg).0
    } else {
        dsp.registers[numreg]
    };
    dsp.registers[DSP_REG_LC] = lc & bitmask(16);

    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(4);
    emu_do_skip_if_zero(dsp);
}

fn emu_dor_mem(dsp: &mut DspCore, periph: &mut dyn DspPeriph, is_aa: bool) {
    let xxxx = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.stack_push(dsp.registers[DSP_REG_LA], dsp.registers[DSP_REG_LC], false);
    dsp.registers[DSP_REG_LA] = dsp.pc.wrapping_add(xxxx) & bitmask(16);
    dsp.cur_inst_len += 1;
    dsp.stack_push(dsp.pc.wrapping_add(dsp.cur_inst_len), dsp.registers[DSP_REG_SR], false);
    dsp.registers[DSP_REG_SR] |= 1 << DSP_SR_LF;

    let memspace = (dsp.cur_inst >> 6) & 1;
    let addr = if is_aa {
        (dsp.cur_inst >> 8) & bitmask(6)
    } else {
        emu_calc_ea(dsp, (dsp.cur_inst >> 8) & bitmask(6)).0
    };
    dsp.registers[DSP_REG_LC] = dsp.read_memory(memspace, addr, periph) & bitmask(16);

    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(4);
    emu_do_skip_if_zero(dsp);
}

fn emu_dor_ea(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_dor_mem(d, p, false);
}

fn emu_dor_aa(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_dor_mem(d, p, true);
}

fn emu_enddo(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    dsp.loop_end();
}

fn emu_logic_x(dsp: &mut DspCore, x: u32, d: usize, is_eor: bool) {
    let reg = DSP_REG_A1 + d;
    if is_eor {
        dsp.registers[reg] = (dsp.registers[reg] ^ x) & bitmask(24);
    } else {
        dsp.registers[reg] = (dsp.registers[reg] | x) & bitmask(24);
    }
    emu_sr_nz24(dsp, dsp.registers[reg]);
}

fn emu_or_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    emu_logic_x(dsp, (dsp.cur_inst >> 8) & bitmask(6), ((dsp.cur_inst >> 3) & 1) as usize, false);
}

fn emu_or_long(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xxxx = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;
    emu_logic_x(dsp, xxxx, ((dsp.cur_inst >> 3) & 1) as usize, false);
}

fn emu_eor_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    emu_logic_x(dsp, (dsp.cur_inst >> 8) & bitmask(6), ((dsp.cur_inst >> 3) & 1) as usize, true);
}

fn emu_eor_long(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xxxx = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;
    emu_logic_x(dsp, xxxx, ((dsp.cur_inst >> 3) & 1) as usize, true);
}

fn emu_extract_do(dsp: &mut DspCore, co: u32, is_unsigned: bool) {
    let s = ((dsp.cur_inst >> 4) & 1) as usize;
    let d = (dsp.cur_inst & 1) as usize;
    let offset = co & bitmask(6);
    let width = (co >> 12) & bitmask(6);

    let v = (emu_acc_get(dsp, s) as u64) & ((1u64 << 56) - 1);
    let mut field = 0u64;
    if width > 0 && offset < 56 {
        field = v >> offset;
        if width < 64 {
            field &= (1u64 << width) - 1;
        }
        if !is_unsigned && width < 64 && ((field >> (width - 1)) & 1) != 0 {
            field |= !0u64 << width;
        }
    }
    field &= (1u64 << 56) - 1;

    dsp.registers[DSP_REG_A0 + d] = (field as u32) & bitmask(24);
    dsp.registers[DSP_REG_A1 + d] = ((field >> 24) as u32) & bitmask(24);
    dsp.registers[DSP_REG_A2 + d] = ((field >> 48) as u32) & bitmask(8);

    emu_acc_eunz(dsp, d);
    dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
}

fn emu_extract_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let co = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;
    emu_extract_do(dsp, co, false);
}

fn emu_extractu_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let co = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;
    emu_extract_do(dsp, co, true);
}

fn emu_extract_reg(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let co = dsp.registers[SSS_REG[((dsp.cur_inst >> 1) & 7) as usize]];
    emu_extract_do(dsp, co, false);
}

fn emu_extractu_reg(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let co = dsp.registers[SSS_REG[((dsp.cur_inst >> 1) & 7) as usize]];
    emu_extract_do(dsp, co, true);
}

fn emu_illegal(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    dsp.add_interrupt(DSP_INTER_ILLEGAL);
}

fn emu_inc(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let d = (dsp.cur_inst & 1) as usize;
    let mut dest = acc_read3(dsp, d);
    let newsr = dsp_add56(&[0, 0, 1], &mut dest);
    acc_write3(dsp, d, dest);
    emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
    dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
    dsp.registers[DSP_REG_SR] |= u32::from(newsr);
    emu_sm_acc(dsp, d, false);
}

fn emu_insert_do(dsp: &mut DspCore, co: u32) {
    let d = (dsp.cur_inst & 1) as usize;
    let offset = co & bitmask(6);
    let width = (co >> 12) & bitmask(6);
    let src = u64::from(dsp.registers[QQQ_REG[((dsp.cur_inst >> 4) & 7) as usize]] & bitmask(24));
    let mut v = (emu_acc_get(dsp, d) as u64) & ((1u64 << 56) - 1);
    if offset < 56 && width > 0 {
        let m = if width >= 64 { u64::MAX } else { (1u64 << width) - 1 };
        let dm = (m << offset) & ((1u64 << 56) - 1);
        v = (v & !dm) | ((src << offset) & dm);
    }
    emu_acc_set(dsp, d, ((v << 8) as i64) >> 8);
    emu_acc_eunz(dsp, d);
    dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
}

fn emu_insert_reg(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let co = dsp.registers[SSS_REG[((dsp.cur_inst >> 1) & 7) as usize]];
    emu_insert_do(dsp, co);
}

fn emu_insert_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let co = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;
    emu_insert_do(dsp, co);
}

fn emu_jcc_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let newpc = dsp.cur_inst & bitmask(12);
    if calc_cc(dsp, (dsp.cur_inst >> 12) & bitmask(4)) {
        dsp.pc = newpc;
        dsp.cur_inst_len = 0;
    }
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_jcc_ea(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let (newpc, _) = emu_calc_ea(dsp, (dsp.cur_inst >> 8) & bitmask(6));
    if calc_cc(dsp, dsp.cur_inst & bitmask(4)) {
        dsp.pc = newpc;
        dsp.cur_inst_len = 0;
    }
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_jmp_ea(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let (newpc, _) = emu_calc_ea(dsp, (dsp.cur_inst >> 8) & bitmask(6));
    dsp.cur_inst_len = 0;
    dsp.pc = newpc;
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_jmp_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    dsp.pc = dsp.cur_inst & bitmask(12);
    dsp.cur_inst_len = 0;
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_jscc_ea(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let (newpc, _) = emu_calc_ea(dsp, (dsp.cur_inst >> 8) & bitmask(6));
    if calc_cc(dsp, dsp.cur_inst & bitmask(4)) {
        dsp.stack_push(dsp.pc.wrapping_add(dsp.cur_inst_len), dsp.registers[DSP_REG_SR], false);
        dsp.pc = newpc;
        dsp.cur_inst_len = 0;
    }
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_jscc_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let newpc = dsp.cur_inst & bitmask(12);
    if calc_cc(dsp, (dsp.cur_inst >> 12) & bitmask(4)) {
        dsp.stack_push(dsp.pc.wrapping_add(dsp.cur_inst_len), dsp.registers[DSP_REG_SR], false);
        dsp.pc = newpc;
        dsp.cur_inst_len = 0;
    }
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_jsr_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let newpc = dsp.cur_inst & bitmask(12);
    emu_branch_to(dsp, newpc, true);
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_jsr_ea(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let (newpc, _) = emu_calc_ea(dsp, (dsp.cur_inst >> 8) & bitmask(6));
    emu_branch_to(dsp, newpc, true);
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_lra_rn(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let r = dsp.registers[DSP_REG_R0 + (((dsp.cur_inst >> 8) & bitmask(3)) as usize)];
    let dst = (dsp.cur_inst & bitmask(5)) as usize;
    dsp.write_reg(dst, dsp.pc.wrapping_add(r) & bitmask(24));
}

fn emu_lra_long(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xxxx = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;
    let dst = (dsp.cur_inst & bitmask(5)) as usize;
    dsp.write_reg(dst, dsp.pc.wrapping_add(xxxx) & bitmask(24));
}

fn emu_lsx(dsp: &mut DspCore, d: usize, n: u32, left: bool) {
    let reg = DSP_REG_A1 + d;
    let mut v = dsp.registers[reg] & bitmask(24);
    let mut c = 0u32;
    if n > 0 {
        if left {
            c = if n <= 24 { (v >> (24 - n)) & 1 } else { 0 };
            v = if n < 24 { (v << n) & bitmask(24) } else { 0 };
        } else {
            c = if n <= 24 { (v >> (n - 1)) & 1 } else { 0 };
            v = if n < 24 { v >> n } else { 0 };
        }
    }
    dsp.registers[reg] = v;
    emu_sr_nz24(dsp, v);
    dsp.registers[DSP_REG_SR] &= bitmask(16) - (1 << DSP_SR_C);
    dsp.registers[DSP_REG_SR] |= c << DSP_SR_C;
}

fn emu_lsl_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    emu_lsx(dsp, (dsp.cur_inst & 1) as usize, (dsp.cur_inst >> 1) & bitmask(5), true);
}

fn emu_lsr_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    emu_lsx(dsp, (dsp.cur_inst & 1) as usize, (dsp.cur_inst >> 1) & bitmask(5), false);
}

fn emu_lsl_reg(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let s = dsp.registers[SSS_REG[((dsp.cur_inst >> 1) & 7) as usize]];
    emu_lsx(dsp, (dsp.cur_inst & 1) as usize, s & bitmask(5), true);
}

fn emu_lsr_reg(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let s = dsp.registers[SSS_REG[((dsp.cur_inst >> 1) & 7) as usize]];
    emu_lsx(dsp, (dsp.cur_inst & 1) as usize, s & bitmask(5), false);
}

fn emu_lua(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let srcreg = ((dsp.cur_inst >> 8) & bitmask(3)) as usize;
    let srcsave = dsp.registers[DSP_REG_R0 + srcreg];
    let _ = emu_calc_ea(dsp, (dsp.cur_inst >> 8) & bitmask(5));
    let srcnew = dsp.registers[DSP_REG_R0 + srcreg];
    dsp.registers[DSP_REG_R0 + srcreg] = srcsave;

    let dstreg = (dsp.cur_inst & bitmask(5)) as usize;
    if dstreg >= DSP_REG_R0 {
        dsp.registers[dstreg] = srcnew;
    } else {
        dsp.write_reg(dstreg, srcnew);
    }
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_lua_rel(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let aa = ((dsp.cur_inst >> 4) & bitmask(4)) + (((dsp.cur_inst >> 11) & bitmask(3)) << 4);
    let addrreg = ((dsp.cur_inst >> 8) & bitmask(3)) as usize;
    let dstreg = (dsp.cur_inst & bitmask(3)) as usize;
    let v = dsp.registers[DSP_REG_R0 + addrreg].wrapping_add(dsp_signextend(7, aa)) & bitmask(24);
    if (dsp.cur_inst & (1 << 3)) != 0 {
        dsp.registers[DSP_REG_N0 + dstreg] = v;
    } else {
        dsp.registers[DSP_REG_R0 + dstreg] = v;
    }
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_mul_to(dsp: &mut DspCore, source: &[u32; 3], d: usize, kk: u32) {
    let mut dest;
    let mut newsr = 0u16;
    if (kk & 2) != 0 {
        dest = acc_read3(dsp, d);
        newsr = dsp_add56(source, &mut dest);
    } else {
        dest = *source;
    }
    if (kk & 1) != 0 {
        newsr ^= dsp_rnd56(dsp, &mut dest);
    }
    acc_write3(dsp, d, dest);
    emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
    dsp.registers[DSP_REG_SR] &= bitmask(16) - (1 << DSP_SR_V);
    if (kk & 2) != 0 {
        dsp.registers[DSP_REG_SR] |= u32::from(newsr) & ((1 << DSP_SR_V) | (1 << DSP_SR_L));
    }
    emu_sm_acc(dsp, d, (kk & 1) != 0);
}

fn emu_mul_n(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    const QQ_REG: [usize; 4] = [DSP_REG_Y1, DSP_REG_X0, DSP_REG_Y0, DSP_REG_X1];
    let n = (dsp.cur_inst >> 8) & bitmask(5);
    let d = ((dsp.cur_inst >> 3) & 1) as usize;
    let k = ((dsp.cur_inst >> 2) & 1) != 0;
    let s = dsp.registers[QQ_REG[((dsp.cur_inst >> 4) & 3) as usize]] & bitmask(24);
    let mut source = [0u32; 3];
    if n == 0 {
        let mut p = i64::from(((s << 8) as i32) >> 8) << 24;
        if k {
            p = -p;
        }
        let u = p as u64;
        source[0] = ((u >> 48) as u32) & bitmask(8);
        source[1] = ((u >> 24) as u32) & bitmask(24);
        source[2] = (u as u32) & bitmask(24);
    } else {
        dsp_mul56(s, 0x80_0000u32 >> n, &mut source, k);
    }
    emu_mul_to(dsp, &source, d, dsp.cur_inst & 3);
}

fn emu_mul_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    const QQ_REG: [usize; 4] = [DSP_REG_X0, DSP_REG_Y0, DSP_REG_X1, DSP_REG_Y1];
    let xxxx = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;
    let d = ((dsp.cur_inst >> 3) & 1) as usize;
    let k = ((dsp.cur_inst >> 2) & 1) != 0;
    let s = dsp.registers[QQ_REG[((dsp.cur_inst >> 4) & 3) as usize]];
    let mut source = [0u32; 3];
    dsp_mul56(xxxx, s, &mut source, k);
    emu_mul_to(dsp, &source, d, dsp.cur_inst & 3);
}

fn emu_mpyi(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xxxx = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;
    let k = ((dsp.cur_inst >> 2) & 1) != 0;
    let d = ((dsp.cur_inst >> 3) & 1) as usize;
    let srcreg = match (dsp.cur_inst >> 4) & bitmask(2) {
        0 => DSP_REG_X0,
        1 => DSP_REG_Y0,
        2 => DSP_REG_X1,
        _ => DSP_REG_Y1,
    };
    let mut source = [0u32; 3];
    dsp_mul56(xxxx, dsp.registers[srcreg], &mut source, k);
    acc_write3(dsp, d, source);
    emu_ccr_update_e_u_n_z(dsp, source[0], source[1], source[2]);
    dsp.registers[DSP_REG_SR] &= bitmask(16) - (1 << DSP_SR_V);
    emu_sm_acc(dsp, d, false);
}

fn emu_mul_mixed(dsp: &mut DspCore, s1_signed: bool, s2_signed: bool, acc: bool, dmac: bool) {
    let d = ((dsp.cur_inst >> 5) & 1) as usize;
    let k = ((dsp.cur_inst >> 4) & 1) != 0;
    let pr = QQQQ_REG[(dsp.cur_inst & 15) as usize];
    let a = dsp.registers[pr[0]] & bitmask(24);
    let b = dsp.registers[pr[1]] & bitmask(24);
    let s1 = if s1_signed { i64::from(((a << 8) as i32) >> 8) } else { i64::from(a) };
    let s2 = if s2_signed { i64::from(((b << 8) as i32) >> 8) } else { i64::from(b) };
    let mut p = (s1 * s2) * 2;
    if k {
        p = -p;
    }
    let r = if acc {
        let mut base = emu_acc_get(dsp, d);
        if dmac {
            base >>= 24;
        }
        let sum = base + p;
        emu_sr_v56(dsp, sum);
        sum
    } else {
        dsp.registers[DSP_REG_SR] &= bitmask(16) - (1 << DSP_SR_V);
        p
    };
    emu_acc_set(dsp, d, emu_wrap56(r));
    emu_acc_eunz(dsp, d);
}

fn emu_mac_su(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    emu_mul_mixed(dsp, ((dsp.cur_inst >> 6) & 1) == 0, false, true, false);
}

fn emu_mpy_su(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    emu_mul_mixed(dsp, ((dsp.cur_inst >> 6) & 1) == 0, false, false, false);
}

fn emu_dmac(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let ss = (((dsp.cur_inst >> 8) & 1) << 1) | ((dsp.cur_inst >> 6) & 1);
    if ss == 1 {
        emu_undefined(dsp);
        return;
    }
    emu_mul_mixed(dsp, ss != 3, ss == 0, true, true);
    if ss == 0 {
        emu_sm_acc(dsp, ((dsp.cur_inst >> 5) & 1) as usize, false);
    }
}

fn emu_merge(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let reg = DSP_REG_A1 + ((dsp.cur_inst & 1) as usize);
    let s = dsp.registers[SSS_REG[((dsp.cur_inst >> 1) & 7) as usize]];
    let v = ((s & bitmask(12)) << 12) | (dsp.registers[reg] & bitmask(12));
    dsp.registers[reg] = v;
    emu_sr_nz24(dsp, v);
}

fn emu_move_xy_long(dsp: &mut DspCore, periph: &mut dyn DspPeriph, space: u32) {
    let xxxx = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;

    let w = (dsp.cur_inst >> 6) & 1;
    let offreg = DSP_REG_R0 + (((dsp.cur_inst >> 8) & bitmask(3)) as usize);
    let numreg = (dsp.cur_inst & bitmask(6)) as usize;
    let addr = dsp.registers[offreg].wrapping_add(xxxx) & bitmask(24);

    if w == 0 {
        let value = if numreg == DSP_REG_A || numreg == DSP_REG_B {
            pm_read_accu24(dsp, numreg).0
        } else {
            dsp.registers[numreg]
        };
        dsp.write_memory(space, addr, value, periph);
    } else {
        let val = dsp.read_memory(space, addr, periph);
        dsp.write_reg(numreg, val);
    }
}

fn emu_move_x_long(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_move_xy_long(d, p, DSP_SPACE_X);
}

fn emu_move_y_long(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_move_xy_long(d, p, DSP_SPACE_Y);
}

fn emu_move_xy_imm(dsp: &mut DspCore, periph: &mut dyn DspPeriph, space: u32) {
    let xxx = (((dsp.cur_inst >> 11) & bitmask(6)) << 1) + ((dsp.cur_inst >> 6) & 1);
    let w = (dsp.cur_inst >> 4) & 1;
    let offreg = DSP_REG_R0 + (((dsp.cur_inst >> 8) & bitmask(3)) as usize);
    let numreg = (dsp.cur_inst & bitmask(4)) as usize;
    let addr = dsp.registers[offreg].wrapping_add(dsp_signextend(7, xxx)) & bitmask(24);

    if w == 0 {
        let value = if numreg == DSP_REG_A || numreg == DSP_REG_B {
            pm_read_accu24(dsp, numreg).0
        } else {
            dsp.registers[numreg]
        };
        dsp.write_memory(space, addr, value, periph);
    } else {
        let val = dsp.read_memory(space, addr, periph);
        dsp.write_reg(numreg, val);
    }
}

fn emu_move_x_imm(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_move_xy_imm(d, p, DSP_SPACE_X);
}

fn emu_move_y_imm(d: &mut DspCore, p: &mut dyn DspPeriph) {
    emu_move_xy_imm(d, p, DSP_SPACE_Y);
}

fn emu_movec_reg(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let numreg2 = ((dsp.cur_inst >> 8) & bitmask(6)) as usize;
    let numreg1 = (dsp.cur_inst & bitmask(6)) as usize;

    if (dsp.cur_inst & (1 << 15)) != 0 {
        let mut value = if numreg2 == DSP_REG_A || numreg2 == DSP_REG_B {
            pm_read_accu24(dsp, numreg2).0
        } else {
            dsp.registers[numreg2]
        };
        if numreg1 == DSP_REG_SR {
            emu_sr_note(dsp, value);
        }
        value &= bitmask(REGISTERS_MASK[numreg1]);
        dsp.write_reg(numreg1, value);
    } else {
        let value = if numreg1 == DSP_REG_SSH {
            dsp.stack_pop().0
        } else {
            let mut v = dsp.registers[numreg1];
            if numreg1 == DSP_REG_SR {
                v |= dsp.sr_ext;
            }
            v
        };

        if numreg2 == DSP_REG_A {
            acc_write3(dsp, 0, word24_to_56(value & bitmask(24)));
        } else if numreg2 == DSP_REG_B {
            acc_write3(dsp, 1, word24_to_56(value & bitmask(24)));
        } else {
            dsp.registers[numreg2] = value & bitmask(REGISTERS_MASK[numreg2]);
        }
    }
}

fn emu_movec_aa(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    let numreg = (dsp.cur_inst & bitmask(6)) as usize;
    let addr = (dsp.cur_inst >> 8) & bitmask(6);
    let memspace = (dsp.cur_inst >> 6) & 1;

    if (dsp.cur_inst & (1 << 15)) != 0 {
        let mut value = dsp.read_memory(memspace, addr, periph);
        if numreg == DSP_REG_SR {
            emu_sr_note(dsp, value);
        }
        value &= bitmask(REGISTERS_MASK[numreg]);
        dsp.write_reg(numreg, value);
    } else {
        let value = if numreg == DSP_REG_SSH {
            dsp.stack_pop().0
        } else {
            let mut v = dsp.registers[numreg];
            if numreg == DSP_REG_SR {
                v |= dsp.sr_ext;
            }
            v
        };
        dsp.write_memory(memspace, addr, value, periph);
    }
}

fn emu_movec_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let numreg = (dsp.cur_inst & bitmask(6)) as usize;
    let mut value = (dsp.cur_inst >> 8) & bitmask(8);
    if numreg == DSP_REG_SR {
        emu_sr_note(dsp, value);
    }
    value &= bitmask(REGISTERS_MASK[numreg]);
    dsp.write_reg(numreg, value);
}

fn emu_movec_ea(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    let numreg = (dsp.cur_inst & bitmask(6)) as usize;
    let ea_mode = (dsp.cur_inst >> 8) & bitmask(6);
    let memspace = (dsp.cur_inst >> 6) & 1;

    if (dsp.cur_inst & (1 << 15)) != 0 {
        let (addr, is_imm) = emu_calc_ea(dsp, ea_mode);
        let mut value = if is_imm { addr } else { dsp.read_memory(memspace, addr, periph) };
        if numreg == DSP_REG_SR {
            emu_sr_note(dsp, value);
        }
        value &= bitmask(REGISTERS_MASK[numreg]);
        dsp.write_reg(numreg, value);
    } else {
        let (addr, _) = emu_calc_ea(dsp, ea_mode);
        let value = if numreg == DSP_REG_SSH {
            dsp.stack_pop().0
        } else {
            let mut v = dsp.registers[numreg];
            if numreg == DSP_REG_SR {
                v |= dsp.sr_ext;
            }
            v
        };
        dsp.write_memory(memspace, addr, value, periph);
    }
}

fn emu_movem_common(dsp: &mut DspCore, periph: &mut dyn DspPeriph, addr: u32) {
    let numreg = (dsp.cur_inst & bitmask(6)) as usize;
    if (dsp.cur_inst & (1 << 15)) != 0 {
        let mut value = dsp.read_memory_p(addr);
        if numreg == DSP_REG_SR {
            emu_sr_note(dsp, value);
        }
        value &= bitmask(REGISTERS_MASK[numreg]);
        dsp.write_reg(numreg, value);
    } else {
        let value = if numreg == DSP_REG_SSH {
            dsp.stack_pop().0
        } else if numreg == DSP_REG_A || numreg == DSP_REG_B {
            pm_read_accu24(dsp, numreg).0
        } else {
            let mut v = dsp.registers[numreg];
            if numreg == DSP_REG_SR {
                v |= dsp.sr_ext;
            }
            v
        };
        dsp.write_memory(DSP_SPACE_P, addr, value, periph);
    }
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(4);
}

fn emu_movem_aa(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    let addr = (dsp.cur_inst >> 8) & bitmask(6);
    emu_movem_common(dsp, periph, addr);
}

fn emu_movem_ea(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    let (addr, _) = emu_calc_ea(dsp, (dsp.cur_inst >> 8) & bitmask(6));
    emu_movem_common(dsp, periph, addr);
}

fn emu_movep_0(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    let addr = 0xFF_FFC0 + (dsp.cur_inst & bitmask(6));
    let memspace = (dsp.cur_inst >> 16) & 1;
    let numreg = ((dsp.cur_inst >> 8) & bitmask(6)) as usize;

    if (dsp.cur_inst & (1 << 15)) != 0 {
        let value = if numreg == DSP_REG_A || numreg == DSP_REG_B {
            pm_read_accu24(dsp, numreg).0
        } else if numreg == DSP_REG_SSH {
            dsp.stack_pop().0
        } else {
            let mut v = dsp.registers[numreg];
            if numreg == DSP_REG_SR {
                v |= dsp.sr_ext;
            }
            v
        };
        dsp.write_memory(memspace, addr, value, periph);
    } else {
        let mut value = dsp.read_memory(memspace, addr, periph);
        if numreg == DSP_REG_SR {
            emu_sr_note(dsp, value);
        }
        value &= bitmask(REGISTERS_MASK[numreg]);
        dsp.write_reg(numreg, value);
    }
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_movep_1(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    let xyaddr = 0xFF_FFC0 + (dsp.cur_inst & bitmask(6));
    let (paddr, _) = emu_calc_ea(dsp, (dsp.cur_inst >> 8) & bitmask(6));
    let memspace = (dsp.cur_inst >> 16) & 1;

    if (dsp.cur_inst & (1 << 15)) != 0 {
        let val = dsp.read_memory_p(paddr);
        dsp.write_memory(memspace, xyaddr, val, periph);
    } else {
        let val = dsp.read_memory(memspace, xyaddr, periph);
        dsp.write_memory(DSP_SPACE_P, paddr, val, periph);
    }
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(4);
}

fn emu_movep_23(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    let peraddr = 0xFF_FFC0 + (dsp.cur_inst & bitmask(6));
    let perspace = (dsp.cur_inst >> 16) & 1;
    let ea_mode = (dsp.cur_inst >> 8) & bitmask(6);
    let easpace = (dsp.cur_inst >> 6) & 1;
    let (addr, is_imm) = emu_calc_ea(dsp, ea_mode);

    if (dsp.cur_inst & (1 << 15)) != 0 {
        let val = if is_imm { addr } else { dsp.read_memory(easpace, addr, periph) };
        dsp.write_memory(perspace, peraddr, val, periph);
    } else {
        let val = dsp.read_memory(perspace, peraddr, periph);
        dsp.write_memory(easpace, addr, val, periph);
    }
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_movep_x_qq(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    let x_addr = 0xFF_FF80 + (dsp.cur_inst & bitmask(6));
    let ea_mode = (dsp.cur_inst >> 8) & bitmask(6);
    let ea_space = (dsp.cur_inst >> 6) & 1;
    let (ea_addr, is_imm) = emu_calc_ea(dsp, ea_mode);

    if (dsp.cur_inst & (1 << 15)) != 0 {
        let val = if is_imm { ea_addr } else { dsp.read_memory(ea_space, ea_addr, periph) };
        dsp.write_memory(DSP_SPACE_X, x_addr, val, periph);
    } else {
        let val = dsp.read_memory(DSP_SPACE_X, x_addr, periph);
        dsp.write_memory(ea_space, ea_addr, val, periph);
    }
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_movep_y_qq(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    let y_addr = 0xFF_FF80 + (dsp.cur_inst & bitmask(6));
    let ea_mode = (dsp.cur_inst >> 8) & bitmask(6);
    let ea_space = (dsp.cur_inst >> 6) & 1;
    let (ea_addr, is_imm) = emu_calc_ea(dsp, ea_mode);

    if (dsp.cur_inst & (1 << 15)) != 0 {
        let val = if is_imm { ea_addr } else { dsp.read_memory(ea_space, ea_addr, periph) };
        dsp.write_memory(DSP_SPACE_Y, y_addr, val, periph);
    } else {
        let val = dsp.read_memory(DSP_SPACE_Y, y_addr, periph);
        dsp.write_memory(ea_space, ea_addr, val, periph);
    }
}

fn emu_movep_qq_p(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    let qaddr = 0xFF_FF80 + (dsp.cur_inst & bitmask(6));
    let space = (dsp.cur_inst >> 6) & 1;
    let (paddr, _) = emu_calc_ea(dsp, (dsp.cur_inst >> 8) & bitmask(6));

    if (dsp.cur_inst & (1 << 15)) != 0 {
        let val = dsp.read_memory_p(paddr);
        dsp.write_memory(space, qaddr, val, periph);
    } else {
        let val = dsp.read_memory(space, qaddr, periph);
        dsp.write_memory(DSP_SPACE_P, paddr, val, periph);
    }
}

fn emu_movep_qq_reg(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    let space = if ((dsp.cur_inst >> 5) & 1) != 0 { DSP_SPACE_Y } else { DSP_SPACE_X };
    let addr = 0xFF_FF80 + ((((dsp.cur_inst >> 6) & 1) << 5) | (dsp.cur_inst & bitmask(5)));
    let numreg = ((dsp.cur_inst >> 8) & bitmask(6)) as usize;

    if (dsp.cur_inst & (1 << 15)) != 0 {
        let value = if numreg == DSP_REG_A || numreg == DSP_REG_B {
            pm_read_accu24(dsp, numreg).0
        } else if numreg == DSP_REG_SSH {
            dsp.stack_pop().0
        } else {
            let mut v = dsp.registers[numreg];
            if numreg == DSP_REG_SR {
                v |= dsp.sr_ext;
            }
            v
        };
        dsp.write_memory(space, addr, value, periph);
    } else {
        let mut value = dsp.read_memory(space, addr, periph);
        if numreg == DSP_REG_SR {
            emu_sr_note(dsp, value);
        }
        value &= bitmask(REGISTERS_MASK[numreg]);
        dsp.write_reg(numreg, value);
    }
}

fn emu_nop(_dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {}

fn emu_norm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let cursr = dsp.registers[DSP_REG_SR];
    let cur_e = (cursr >> DSP_SR_E) & 1;
    let cur_euz = (!cur_e) & ((cursr >> DSP_SR_U) & 1) & (!((cursr >> DSP_SR_Z) & 1)) & 1;

    let d = ((dsp.cur_inst >> 3) & 1) as usize;
    let mut dest = acc_read3(dsp, d);
    let rreg = DSP_REG_R0 + (((dsp.cur_inst >> 8) & bitmask(3)) as usize);

    let newsr = if cur_euz != 0 {
        let f = dsp_asl56(&mut dest, 1);
        dsp.registers[rreg] = dsp.registers[rreg].wrapping_sub(1) & bitmask(16);
        f
    } else if cur_e != 0 {
        let f = dsp_asr56(&mut dest, 1);
        dsp.registers[rreg] = dsp.registers[rreg].wrapping_add(1) & bitmask(16);
        f
    } else {
        0
    };

    acc_write3(dsp, d, dest);
    emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
    dsp.registers[DSP_REG_SR] &= bitmask(16) - (1 << DSP_SR_V);
    dsp.registers[DSP_REG_SR] |= u32::from(newsr) & ((1 << DSP_SR_V) | (1 << DSP_SR_L));
}

fn emu_normf(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let d = (dsp.cur_inst & 1) as usize;
    let s = dsp.registers[SSS_REG[((dsp.cur_inst >> 1) & 7) as usize]] & bitmask(24);
    let mut dest = acc_read3(dsp, d);
    let newsr = if (s & (1 << 23)) != 0 {
        let n = ((s | 0xFF00_0000) as i32).wrapping_neg() as u32;
        dsp_asl56(&mut dest, n.min(56)) & ((1 << DSP_SR_V) | (1 << DSP_SR_L))
    } else {
        dsp_asr56(&mut dest, s.min(56));
        0
    };
    acc_write3(dsp, d, dest);
    dsp.registers[DSP_REG_SR] &= bitmask(16) - (1 << DSP_SR_V);
    dsp.registers[DSP_REG_SR] |= u32::from(newsr);
    emu_acc_eunz(dsp, d);
}

fn emu_ori(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let value = (dsp.cur_inst >> 8) & bitmask(8);
    match dsp.cur_inst & bitmask(2) {
        0 => dsp.registers[DSP_REG_SR] |= value << 8,
        1 => dsp.registers[DSP_REG_SR] |= value,
        2 => dsp.registers[DSP_REG_OMR] |= value,
        _ => {}
    }
}

fn emu_pcache_ea(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let _ = emu_calc_ea(dsp, (dsp.cur_inst >> 8) & bitmask(6));
}

fn emu_pcache_rel(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    dsp.cur_inst_len += 1;
}

fn emu_rep_aa(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    dsp.registers[DSP_REG_LCSAVE] = dsp.registers[DSP_REG_LC];
    dsp.pc_on_rep = 1;
    dsp.loop_rep = 1;
    dsp.registers[DSP_REG_LC] =
        dsp.read_memory((dsp.cur_inst >> 6) & 1, (dsp.cur_inst >> 8) & bitmask(6), periph);
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_rep_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    dsp.registers[DSP_REG_LCSAVE] = dsp.registers[DSP_REG_LC];
    dsp.pc_on_rep = 1;
    dsp.loop_rep = 1;
    dsp.registers[DSP_REG_LC] =
        ((dsp.cur_inst >> 8) & bitmask(8)) + ((dsp.cur_inst & bitmask(4)) << 8);
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_rep_ea(dsp: &mut DspCore, periph: &mut dyn DspPeriph) {
    dsp.registers[DSP_REG_LCSAVE] = dsp.registers[DSP_REG_LC];
    dsp.pc_on_rep = 1;
    dsp.loop_rep = 1;
    let (addr, _) = emu_calc_ea(dsp, (dsp.cur_inst >> 8) & bitmask(6));
    dsp.registers[DSP_REG_LC] = dsp.read_memory((dsp.cur_inst >> 6) & 1, addr, periph);
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_rep_reg(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    dsp.registers[DSP_REG_LCSAVE] = dsp.registers[DSP_REG_LC];
    dsp.pc_on_rep = 1;
    dsp.loop_rep = 1;
    let numreg = ((dsp.cur_inst >> 8) & bitmask(6)) as usize;
    let lc = if numreg == DSP_REG_A || numreg == DSP_REG_B {
        pm_read_accu24(dsp, numreg).0
    } else {
        dsp.registers[numreg]
    };
    dsp.registers[DSP_REG_LC] = lc & bitmask(16);
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_reset(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_rti(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let (newpc, newsr) = dsp.stack_pop();
    dsp.pc = newpc;
    dsp.registers[DSP_REG_SR] = newsr;
    dsp.cur_inst_len = 0;
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_rts(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let (newpc, _newsr) = dsp.stack_pop();
    dsp.pc = newpc;
    dsp.cur_inst_len = 0;
    dsp.instr_cycle = dsp.instr_cycle.wrapping_add(2);
}

fn emu_stop(_dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    log::trace!(target: "apu", "dsp: STOP instruction");
}

fn emu_sub_x(dsp: &mut DspCore, x: u32, d: usize) {
    let mut dest = acc_read3(dsp, d);
    let source = word24_to_56(x);
    let newsr = dsp_sub56(&source, &mut dest);
    acc_write3(dsp, d, dest);
    emu_ccr_update_e_u_n_z(dsp, dest[0], dest[1], dest[2]);
    dsp.registers[DSP_REG_SR] &= bitmask(16) - ((1 << DSP_SR_V) | (1 << DSP_SR_C));
    dsp.registers[DSP_REG_SR] |= u32::from(newsr);
    emu_sm_acc(dsp, d, false);
}

fn emu_sub_imm(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    emu_sub_x(dsp, (dsp.cur_inst >> 8) & bitmask(6), ((dsp.cur_inst >> 3) & 1) as usize);
}

fn emu_sub_long(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let xxxx = dsp.read_memory_p(dsp.pc.wrapping_add(1));
    dsp.cur_inst_len += 1;
    emu_sub_x(dsp, xxxx, ((dsp.cur_inst >> 3) & 1) as usize);
}

fn emu_tcc(dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    let cc_code = (dsp.cur_inst >> 12) & bitmask(4);

    // `Tcc S2, D2`: address-register-only conditional transfer.
    if (dsp.cur_inst & 0x01_0800) == 0x00_0800 {
        if calc_cc(dsp, cc_code) {
            let src = DSP_REG_R0 + (((dsp.cur_inst >> 8) & bitmask(3)) as usize);
            let dst = DSP_REG_R0 + ((dsp.cur_inst & bitmask(3)) as usize);
            dsp.registers[dst] = dsp.registers[src];
        }
        return;
    }

    if calc_cc(dsp, cc_code) {
        let pair = REGISTERS_TCC[((dsp.cur_inst >> 3) & bitmask(4)) as usize];
        let regsrc1 = pair[0];
        let regdest1 = pair[1];

        let val = if regsrc1 == DSP_REG_A {
            acc_read3(dsp, 0)
        } else if regsrc1 == DSP_REG_B {
            acc_read3(dsp, 1)
        } else {
            word24_to_56(dsp.registers[regsrc1])
        };

        if regdest1 == DSP_REG_A {
            acc_write3(dsp, 0, val);
        } else {
            acc_write3(dsp, 1, val);
        }

        if (dsp.cur_inst & (1 << 16)) != 0 {
            let src2 = DSP_REG_R0 + (((dsp.cur_inst >> 8) & bitmask(3)) as usize);
            let dst2 = DSP_REG_R0 + ((dsp.cur_inst & bitmask(3)) as usize);
            dsp.registers[dst2] = dsp.registers[src2];
        }
    }
}

fn emu_wait(_dsp: &mut DspCore, _periph: &mut dyn DspPeriph) {
    log::trace!(target: "apu", "dsp: WAIT instruction");
}

// Non-parallel opcode decode table.

/// Additional effective-address mode filter on a non-parallel opcode template.
#[derive(Clone, Copy)]
enum MatchFilter {
    None,
    /// Table A-16: register modes, absolute address (`110000`), and immediate (`110100`).
    MmmRrr,
    /// Table A-18: register modes and absolute address (`110000`), no immediate.
    A18,
    /// Table A-19: register modes only (`MMM != 110`).
    A19,
}

impl MatchFilter {
    const fn matches(self, op: u32) -> bool {
        let rrr = (op >> 8) & 7;
        let mmm = (op >> 11) & 7;
        match self {
            Self::None => true,
            Self::MmmRrr => mmm != 6 || rrr == 0 || rrr == 4,
            Self::A18 => mmm != 6 || rrr == 0,
            Self::A19 => mmm != 6,
        }
    }
}

type NonParHandler = fn(&mut DspCore, &mut dyn DspPeriph);

struct OpcodeEntry {
    #[cfg(all(
        feature = "dsp-recompiler",
        any(
            all(target_arch = "x86_64", any(unix, windows)),
            all(
                target_arch = "aarch64",
                any(target_os = "macos", target_os = "linux", target_os = "android")
            )
        )
    ))]
    template: &'static str,
    name: &'static str,
    mask: u32,
    expected: u32,
    filter: MatchFilter,
    handler: Option<NonParHandler>,
}

const fn make_entry(
    template: &'static str,
    name: &'static str,
    handler: Option<NonParHandler>,
    filter: MatchFilter,
) -> OpcodeEntry {
    let bytes = template.as_bytes();
    assert!(bytes.len() == 24);
    let mut mask = 0u32;
    let mut expected = 0u32;
    let mut j = 0usize;
    while j < 24 {
        let b = bytes[j];
        if b == b'0' || b == b'1' {
            let bit = 1u32 << (23 - j);
            mask |= bit;
            if b == b'1' {
                expected |= bit;
            }
        }
        j += 1;
    }
    OpcodeEntry {
        #[cfg(all(
            feature = "dsp-recompiler",
            any(
                all(target_arch = "x86_64", any(unix, windows)),
                all(
                    target_arch = "aarch64",
                    any(target_os = "macos", target_os = "linux", target_os = "android")
                )
            )
        ))]
        template,
        name,
        mask,
        expected,
        filter,
        handler,
    }
}

/// Complete non-parallel opcode table in priority order, matching the reference.
const NONPARALLEL_OPCODES: [OpcodeEntry; 187] = [
    make_entry("0000000101iiiiii1000d000", "add #xx, D", Some(emu_add_imm), MatchFilter::None),
    make_entry("00000001010000001100d000", "add #xxxx, D", Some(emu_add_long), MatchFilter::None),
    make_entry("0000000101iiiiii1000d110", "and #xx, D", Some(emu_and_imm), MatchFilter::None),
    make_entry("00000001010000001100d110", "and #xxxx, D", Some(emu_and_long), MatchFilter::None),
    make_entry("00000000iiiiiiii101110EE", "andi #xx, D", Some(emu_andi), MatchFilter::None),
    make_entry("0000110000011101SiiiiiiD", "asl #ii, S2, D", Some(emu_asl_imm), MatchFilter::None),
    make_entry("0000110000011110010SsssD", "asl S1, S2, D", Some(emu_asl_reg), MatchFilter::None),
    make_entry("0000110000011100SiiiiiiD", "asr #ii, S2, D", Some(emu_asr_imm), MatchFilter::None),
    make_entry("0000110000011110011SsssD", "asr S1, S2, D", Some(emu_asr_reg), MatchFilter::None),
    make_entry("00001101000100000100CCCC", "bcc xxxx", Some(emu_bcc_long), MatchFilter::None),
    make_entry("00000101CCCC01aaaa0aaaaa", "bcc xxx", Some(emu_bcc_imm), MatchFilter::None),
    make_entry("0000110100011RRR0100CCCC", "bcc Rn", Some(emu_bcc_rn), MatchFilter::None),
    make_entry(
        "0000101101MMMRRR0S0bbbbb",
        "bchg #n, [X or Y]:ea",
        Some(emu_bchg_ea),
        MatchFilter::MmmRrr,
    ),
    make_entry(
        "0000101100aaaaaa0S0bbbbb",
        "bchg #n, [X or Y]:aa",
        Some(emu_bchg_aa),
        MatchFilter::None,
    ),
    make_entry(
        "0000101110pppppp0S0bbbbb",
        "bchg #n, [X or Y]:pp",
        Some(emu_bchg_pp),
        MatchFilter::None,
    ),
    make_entry(
        "0000000101qqqqqq0S0bbbbb",
        "bchg #n, [X or Y]:qq",
        Some(emu_bchg_qq),
        MatchFilter::None,
    ),
    make_entry("0000101111DDDDDD010bbbbb", "bchg, #n, D", Some(emu_bchg_reg), MatchFilter::None),
    make_entry(
        "0000101001MMMRRR0S0bbbbb",
        "bclr #n, [X or Y]:ea",
        Some(emu_bclr_ea),
        MatchFilter::MmmRrr,
    ),
    make_entry(
        "0000101000aaaaaa0S0bbbbb",
        "bclr #n, [X or Y]:aa",
        Some(emu_bclr_aa),
        MatchFilter::None,
    ),
    make_entry(
        "0000101010pppppp0S0bbbbb",
        "bclr #n, [X or Y]:pp",
        Some(emu_bclr_pp),
        MatchFilter::None,
    ),
    make_entry(
        "0000000100qqqqqq0S0bbbbb",
        "bclr #n, [X or Y]:qq",
        Some(emu_bclr_qq),
        MatchFilter::None,
    ),
    make_entry("0000101011DDDDDD010bbbbb", "bclr #n, D", Some(emu_bclr_reg), MatchFilter::None),
    make_entry("000011010001000011000000", "bra xxxx", Some(emu_bra_long), MatchFilter::None),
    make_entry("00000101000011aaaa0aaaaa", "bra xxx", Some(emu_bra_imm), MatchFilter::None),
    make_entry("0000110100011RRR11000000", "bra Rn", Some(emu_bra_rn), MatchFilter::None),
    make_entry(
        "0000110010MMMRRR0S0bbbbb",
        "brclr #n, [X or Y]:ea, xxxx",
        Some(emu_brclr_ea),
        MatchFilter::A19,
    ),
    make_entry(
        "0000110010aaaaaa1S0bbbbb",
        "brclr #n, [X or Y]:aa, xxxx",
        Some(emu_brclr_aa),
        MatchFilter::None,
    ),
    make_entry(
        "0000110011pppppp0S0bbbbb",
        "brclr #n, [X or Y]:pp, xxxx",
        Some(emu_brclr_pp),
        MatchFilter::None,
    ),
    make_entry(
        "0000010010qqqqqq0S0bbbbb",
        "brclr #n, [X or Y]:qq, xxxx",
        Some(emu_brclr_qq),
        MatchFilter::None,
    ),
    make_entry(
        "0000110011DDDDDD100bbbbb",
        "brclr #n, S, xxxx",
        Some(emu_brclr_reg),
        MatchFilter::None,
    ),
    make_entry("00000000000000100001CCCC", "brkcc", Some(emu_brkcc), MatchFilter::None),
    make_entry(
        "0000110010MMMRRR0S1bbbbb",
        "brset #n, [X or Y]:ea, xxxx",
        Some(emu_brset_ea),
        MatchFilter::A19,
    ),
    make_entry(
        "0000110010aaaaaa1S1bbbbb",
        "brset #n, [X or Y]:aa, xxxx",
        Some(emu_brset_aa),
        MatchFilter::None,
    ),
    make_entry(
        "0000110011pppppp0S1bbbbb",
        "brset #n, [X or Y]:pp, xxxx",
        Some(emu_brset_pp),
        MatchFilter::None,
    ),
    make_entry(
        "0000010010qqqqqq0S1bbbbb",
        "brset #n, [X or Y]:qq, xxxx",
        Some(emu_brset_qq),
        MatchFilter::None,
    ),
    make_entry(
        "0000110011DDDDDD101bbbbb",
        "brset #n, S, xxxx",
        Some(emu_brset_reg),
        MatchFilter::None,
    ),
    make_entry("00001101000100000000CCCC", "bscc xxxx", Some(emu_bscc_long), MatchFilter::None),
    make_entry("00000101CCCC00aaaa0aaaaa", "bscc xxx", Some(emu_bscc_imm), MatchFilter::None),
    make_entry("0000110100011RRR0000CCCC", "bscc Rn", Some(emu_bscc_rn), MatchFilter::None),
    make_entry(
        "0000110110MMMRRR0S0bbbbb",
        "bsclr #n, [X or Y]:ea, xxxx",
        Some(emu_bsclr_ea),
        MatchFilter::A19,
    ),
    make_entry(
        "0000110110aaaaaa1S0bbbbb",
        "bsclr #n, [X or Y]:aa, xxxx",
        Some(emu_bsclr_aa),
        MatchFilter::None,
    ),
    make_entry(
        "0000010010qqqqqq1S0bbbbb",
        "bsclr #n, [X or Y]:qq, xxxx",
        Some(emu_bsclr_qq),
        MatchFilter::None,
    ),
    make_entry(
        "0000110111pppppp0S0bbbbb",
        "bsclr #n, [X or Y]:pp, xxxx",
        Some(emu_bsclr_pp),
        MatchFilter::None,
    ),
    make_entry(
        "0000110111DDDDDD100bbbbb",
        "bsclr, #n, S, xxxx",
        Some(emu_bsclr_reg),
        MatchFilter::None,
    ),
    make_entry(
        "0000101001MMMRRR0S1bbbbb",
        "bset #n, [X or Y]:ea",
        Some(emu_bset_ea),
        MatchFilter::MmmRrr,
    ),
    make_entry(
        "0000101000aaaaaa0S1bbbbb",
        "bset #n, [X or Y]:aa",
        Some(emu_bset_aa),
        MatchFilter::None,
    ),
    make_entry(
        "0000101010pppppp0S1bbbbb",
        "bset #n, [X or Y]:pp",
        Some(emu_bset_pp),
        MatchFilter::None,
    ),
    make_entry(
        "0000000100qqqqqq0S1bbbbb",
        "bset #n, [X or Y]:qq",
        Some(emu_bset_qq),
        MatchFilter::None,
    ),
    make_entry("0000101011DDDDDD011bbbbb", "bset, #n, D", Some(emu_bset_reg), MatchFilter::None),
    make_entry("000011010001000010000000", "bsr xxxx", Some(emu_bsr_long), MatchFilter::None),
    make_entry("00000101000010aaaa0aaaaa", "bsr xxx", Some(emu_bsr_imm), MatchFilter::None),
    make_entry("0000110100011RRR10000000", "bsr Rn", Some(emu_bsr_rn), MatchFilter::None),
    make_entry(
        "0000110110MMMRRR0S1bbbbb",
        "bsset #n, [X or Y]:ea, xxxx",
        Some(emu_bsset_ea),
        MatchFilter::A19,
    ),
    make_entry(
        "0000110110aaaaaa1S1bbbbb",
        "bsset #n, [X or Y]:aa, xxxx",
        Some(emu_bsset_aa),
        MatchFilter::None,
    ),
    make_entry(
        "0000110111pppppp0S1bbbbb",
        "bsset #n, [X or Y]:pp, xxxx",
        Some(emu_bsset_pp),
        MatchFilter::None,
    ),
    make_entry(
        "0000010010qqqqqq1S1bbbbb",
        "bsset #n, [X or Y]:qq, xxxx",
        Some(emu_bsset_qq),
        MatchFilter::None,
    ),
    make_entry(
        "0000110111DDDDDD101bbbbb",
        "bsset #n, S, xxxx",
        Some(emu_bsset_reg),
        MatchFilter::None,
    ),
    make_entry(
        "0000101101MMMRRR0S1bbbbb",
        "btst #n, [X or Y]:ea",
        Some(emu_btst_ea),
        MatchFilter::A18,
    ),
    make_entry(
        "0000101100aaaaaa0S1bbbbb",
        "btst #n, [X or Y]:aa",
        Some(emu_btst_aa),
        MatchFilter::None,
    ),
    make_entry(
        "0000101110pppppp0S1bbbbb",
        "btst #n, [X or Y]:pp",
        Some(emu_btst_pp),
        MatchFilter::None,
    ),
    make_entry(
        "0000000101qqqqqq0S1bbbbb",
        "btst #n, [X or Y]:qq",
        Some(emu_btst_qq),
        MatchFilter::None,
    ),
    make_entry("0000101111DDDDDD011bbbbb", "btst #n, D", Some(emu_btst_reg), MatchFilter::None),
    make_entry("0000110000011110000000SD", "clb S, D", Some(emu_clb), MatchFilter::None),
    make_entry("0000000101iiiiii1000d101", "cmp #xx, S2", Some(emu_cmp_imm), MatchFilter::None),
    make_entry("00000001010000001100d101", "cmp #xxxx, S2", Some(emu_cmp_long), MatchFilter::None),
    make_entry("00001100000111111111gggd", "cmpu S1, S2", Some(emu_cmpu), MatchFilter::None),
    make_entry("000000000000001000000000", "debug", None, MatchFilter::None),
    make_entry("00000000000000110000CCCC", "debugcc", None, MatchFilter::None),
    make_entry("00000000000000000000101d", "dec D", Some(emu_dec), MatchFilter::None),
    make_entry("000000011000000001JJd000", "div S, D", Some(emu_div), MatchFilter::None),
    make_entry("000000010010010s1sdkQQQQ", "dmac S1, S2, D", Some(emu_dmac), MatchFilter::None),
    make_entry(
        "0000011001MMMRRR0S000000",
        "do [X or Y]:ea, expr",
        Some(emu_do_ea),
        MatchFilter::A19,
    ),
    make_entry(
        "0000011000aaaaaa0S000000",
        "do [X or Y]:aa, expr",
        Some(emu_do_aa),
        MatchFilter::None,
    ),
    make_entry("00000110iiiiiiii1000hhhh", "do #xxx, expr", Some(emu_do_imm), MatchFilter::None),
    make_entry("0000011011DDDDDD00000000", "do S, expr", Some(emu_do_reg), MatchFilter::None),
    make_entry("000000000000001000000011", "do_f", None, MatchFilter::None),
    make_entry(
        "0000011001MMMRRR0S010000",
        "dor [X or Y]:ea, label",
        Some(emu_dor_ea),
        MatchFilter::A19,
    ),
    make_entry(
        "0000011000aaaaaa0S010000",
        "dor [X or Y]:aa, label",
        Some(emu_dor_aa),
        MatchFilter::None,
    ),
    make_entry("00000110iiiiiiii1001hhhh", "dor #xxx, label", Some(emu_dor_imm), MatchFilter::None),
    make_entry("0000011011DDDDDD00010000", "dor S, label", Some(emu_dor_reg), MatchFilter::None),
    make_entry("000000000000001000000010", "dor_f", None, MatchFilter::None),
    make_entry("000000000000000010001100", "enddo", Some(emu_enddo), MatchFilter::None),
    make_entry("0000000101iiiiii1000d011", "eor #xx, D", Some(emu_eor_imm), MatchFilter::None),
    make_entry("00000001010000001100d011", "eor #xxxx, D", Some(emu_eor_long), MatchFilter::None),
    make_entry(
        "0000110000011010000sSSSD",
        "extract S1, S2, D",
        Some(emu_extract_reg),
        MatchFilter::None,
    ),
    make_entry(
        "0000110000011000000s000D",
        "extract #CO, S2, D",
        Some(emu_extract_imm),
        MatchFilter::None,
    ),
    make_entry(
        "0000110000011010100sSSSD",
        "extractu S1, S2, D",
        Some(emu_extractu_reg),
        MatchFilter::None,
    ),
    make_entry(
        "0000110000011000100s000D",
        "extractu #CO, S2, D",
        Some(emu_extractu_imm),
        MatchFilter::None,
    ),
    make_entry("000000000000000000000101", "ill", Some(emu_illegal), MatchFilter::None),
    make_entry("00000000000000000000100d", "inc D", Some(emu_inc), MatchFilter::None),
    make_entry(
        "00001100000110110qqqSSSD",
        "insert S1, S2, D",
        Some(emu_insert_reg),
        MatchFilter::None,
    ),
    make_entry(
        "00001100000110010qqq000D",
        "insert #CO, S2, D",
        Some(emu_insert_imm),
        MatchFilter::None,
    ),
    make_entry("00001110CCCCaaaaaaaaaaaa", "jcc xxx", Some(emu_jcc_imm), MatchFilter::None),
    make_entry("0000101011MMMRRR1010CCCC", "jcc ea", Some(emu_jcc_ea), MatchFilter::A18),
    make_entry(
        "0000101001MMMRRR1S0bbbbb",
        "jclr #n, [X or Y]:ea, xxxx",
        Some(emu_jclr_ea),
        MatchFilter::A19,
    ),
    make_entry(
        "0000101000aaaaaa1S0bbbbb",
        "jclr #n, [X or Y]:aa, xxxx",
        Some(emu_jclr_aa),
        MatchFilter::None,
    ),
    make_entry(
        "0000101010pppppp1S0bbbbb",
        "jclr #n, [X or Y]:pp, xxxx",
        Some(emu_jclr_pp),
        MatchFilter::None,
    ),
    make_entry(
        "0000000110qqqqqq1S0bbbbb",
        "jclr #n, [X or Y]:qq, xxxx",
        Some(emu_jclr_qq),
        MatchFilter::None,
    ),
    make_entry(
        "0000101011DDDDDD000bbbbb",
        "jclr #n, S, xxxx",
        Some(emu_jclr_reg),
        MatchFilter::None,
    ),
    make_entry("0000101011MMMRRR10000000", "jmp ea", Some(emu_jmp_ea), MatchFilter::A18),
    make_entry("000011000000aaaaaaaaaaaa", "jmp xxx", Some(emu_jmp_imm), MatchFilter::None),
    make_entry("00001111CCCCaaaaaaaaaaaa", "jscc xxx", Some(emu_jscc_imm), MatchFilter::None),
    make_entry("0000101111MMMRRR1010CCCC", "jscc ea", Some(emu_jscc_ea), MatchFilter::A18),
    make_entry(
        "0000101101MMMRRR1S0bbbbb",
        "jsclr #n, [X or Y]:ea, xxxx",
        Some(emu_jsclr_ea),
        MatchFilter::A19,
    ),
    make_entry(
        "0000101100aaaaaa1S0bbbbb",
        "jsclr #n, [X or Y]:aa, xxxx",
        Some(emu_jsclr_aa),
        MatchFilter::None,
    ),
    make_entry(
        "0000101110pppppp1S0bbbbb",
        "jsclr #n, [X or Y]:pp, xxxx",
        Some(emu_jsclr_pp),
        MatchFilter::None,
    ),
    make_entry(
        "0000000111qqqqqq1S0bbbbb",
        "jsclr #n, [X or Y]:qq, xxxx",
        Some(emu_jsclr_qq),
        MatchFilter::None,
    ),
    make_entry(
        "0000101111DDDDDD000bbbbb",
        "jsclr #n, S, xxxx",
        Some(emu_jsclr_reg),
        MatchFilter::None,
    ),
    make_entry(
        "0000101001MMMRRR1S1bbbbb",
        "jset #n, [X or Y]:ea, xxxx",
        Some(emu_jset_ea),
        MatchFilter::A19,
    ),
    make_entry(
        "0000101000aaaaaa1S1bbbbb",
        "jset #n, [X or Y]:aa, xxxx",
        Some(emu_jset_aa),
        MatchFilter::None,
    ),
    make_entry(
        "0000101010pppppp1S1bbbbb",
        "jset #n, [X or Y]:pp, xxxx",
        Some(emu_jset_pp),
        MatchFilter::None,
    ),
    make_entry(
        "0000000110qqqqqq1S1bbbbb",
        "jset #n, [X or Y]:qq, xxxx",
        Some(emu_jset_qq),
        MatchFilter::None,
    ),
    make_entry(
        "0000101011DDDDDD001bbbbb",
        "jset #n, S, xxxx",
        Some(emu_jset_reg),
        MatchFilter::None,
    ),
    make_entry("0000101111MMMRRR10000000", "jsr ea", Some(emu_jsr_ea), MatchFilter::A18),
    make_entry("000011010000aaaaaaaaaaaa", "jsr xxx", Some(emu_jsr_imm), MatchFilter::None),
    make_entry(
        "0000101101MMMRRR1S1bbbbb",
        "jsset #n, [X or Y]:ea, xxxx",
        Some(emu_jsset_ea),
        MatchFilter::A19,
    ),
    make_entry(
        "0000101100aaaaaa1S1bbbbb",
        "jsset #n, [X or Y]:aa, xxxx",
        Some(emu_jsset_aa),
        MatchFilter::None,
    ),
    make_entry(
        "0000101110pppppp1S1bbbbb",
        "jsset #n, [X or Y]:pp, xxxx",
        Some(emu_jsset_pp),
        MatchFilter::None,
    ),
    make_entry(
        "0000000111qqqqqq1S1bbbbb",
        "jsset #n, [X or Y]:qq, xxxx",
        Some(emu_jsset_qq),
        MatchFilter::None,
    ),
    make_entry(
        "0000101111DDDDDD001bbbbb",
        "jsset #n, S, xxxx",
        Some(emu_jsset_reg),
        MatchFilter::None,
    ),
    make_entry("0000010011000RRR000ddddd", "lra Rn, D", Some(emu_lra_rn), MatchFilter::None),
    make_entry("0000010001000000010ddddd", "lra xxxx, D", Some(emu_lra_long), MatchFilter::None),
    make_entry("000011000001111010iiiiiD", "lsl #ii, D", Some(emu_lsl_imm), MatchFilter::None),
    make_entry("00001100000111100001sssD", "lsl S, D", Some(emu_lsl_reg), MatchFilter::None),
    make_entry("000011000001111011iiiiiD", "lsr #ii, D", Some(emu_lsr_imm), MatchFilter::None),
    make_entry("00001100000111100011sssD", "lsr S, D", Some(emu_lsr_reg), MatchFilter::None),
    make_entry("00000100010MMRRR000ddddd", "lua ea, D", Some(emu_lua), MatchFilter::None),
    make_entry(
        "0000010000aaaRRRaaaadddd",
        "lua (Rn + aa), D",
        Some(emu_lua_rel),
        MatchFilter::None,
    ),
    make_entry("00000001000sssss11QQdk10", "mac S, #n, D", Some(emu_mul_n), MatchFilter::None),
    make_entry(
        "000000010100000111qqdk10",
        "maci #xxxx, S, D",
        Some(emu_mul_imm),
        MatchFilter::None,
    ),
    make_entry(
        "00000001001001101sdkQQQQ",
        "mac_s_u S1, S2, D",
        Some(emu_mac_su),
        MatchFilter::None,
    ),
    make_entry("00000001000sssss11QQdk11", "macr S, #n, D", Some(emu_mul_n), MatchFilter::None),
    make_entry(
        "000000010100000111qqdk11",
        "macri #xxxx, S, D",
        Some(emu_mul_imm),
        MatchFilter::None,
    ),
    make_entry("00001100000110111000sssD", "merge S, D", Some(emu_merge), MatchFilter::None),
    make_entry(
        "0000101001110RRR1WDDDDDD",
        "move X:(Rn + xxxx) <-> R",
        Some(emu_move_x_long),
        MatchFilter::None,
    ),
    make_entry(
        "0000101101110RRR1WDDDDDD",
        "move Y:(Rn + xxxx) <-> R",
        Some(emu_move_y_long),
        MatchFilter::None,
    ),
    make_entry(
        "0000001aaaaaaRRR1a0WDDDD",
        "move X:(Rn + xxx) <-> R",
        Some(emu_move_x_imm),
        MatchFilter::None,
    ),
    make_entry(
        "0000001aaaaaaRRR1a1WDDDD",
        "move Y:(Rn + xxx) <-> R",
        Some(emu_move_y_imm),
        MatchFilter::None,
    ),
    make_entry(
        "00000101W1MMMRRR0s1ddddd",
        "movec [X or Y]:ea <-> R",
        Some(emu_movec_ea),
        MatchFilter::MmmRrr,
    ),
    make_entry(
        "00000101W0aaaaaa0s1ddddd",
        "movec [X or Y]:aa <-> R",
        Some(emu_movec_aa),
        MatchFilter::None,
    ),
    make_entry("00000100W1eeeeee101ddddd", "movec R1, R2", Some(emu_movec_reg), MatchFilter::None),
    make_entry("00000101iiiiiiii101ddddd", "movec #xx, D1", Some(emu_movec_imm), MatchFilter::None),
    make_entry(
        "00000111W1MMMRRR10dddddd",
        "movem P:ea <-> R",
        Some(emu_movem_ea),
        MatchFilter::A18,
    ),
    make_entry(
        "00000111W0aaaaaa00dddddd",
        "movem P:aa <-> R",
        Some(emu_movem_aa),
        MatchFilter::None,
    ),
    make_entry(
        "0000100sW1MMMRRR1Spppppp",
        "movep [X or Y]:ea <-> [X or Y]:pp",
        Some(emu_movep_23),
        MatchFilter::MmmRrr,
    ),
    make_entry(
        "00000111W1MMMRRR0Sqqqqqq",
        "movep [X or Y]:ea <-> X:qq",
        Some(emu_movep_x_qq),
        MatchFilter::MmmRrr,
    ),
    make_entry(
        "00000111W0MMMRRR1Sqqqqqq",
        "movep [X or Y]:ea <-> Y:qq",
        Some(emu_movep_y_qq),
        MatchFilter::MmmRrr,
    ),
    make_entry(
        "0000100sW1MMMRRR01pppppp",
        "movep [X or Y]:pp <-> P:ea",
        Some(emu_movep_1),
        MatchFilter::MmmRrr,
    ),
    make_entry(
        "000000001WMMMRRR0sqqqqqq",
        "movep [X or Y]:qq <-> P:ea",
        Some(emu_movep_qq_p),
        MatchFilter::MmmRrr,
    ),
    make_entry(
        "0000100sW1dddddd00pppppp",
        "movep [X or Y]:pp <-> R",
        Some(emu_movep_0),
        MatchFilter::None,
    ),
    make_entry(
        "00000100W1dddddd1q0qqqqq",
        "movep X:qq <-> R",
        Some(emu_movep_qq_reg),
        MatchFilter::None,
    ),
    make_entry(
        "00000100W1dddddd0q1qqqqq",
        "movep Y:qq <-> R",
        Some(emu_movep_qq_reg),
        MatchFilter::None,
    ),
    make_entry("00000001000sssss11QQdk00", "mpy S, #n, D", Some(emu_mul_n), MatchFilter::None),
    make_entry(
        "00000001001001111sdkQQQQ",
        "mpy_s_u S1, S2, D",
        Some(emu_mpy_su),
        MatchFilter::None,
    ),
    make_entry("000000010100000111qqdk00", "mpyi #xxxx, S, D", Some(emu_mpyi), MatchFilter::None),
    make_entry("00000001000sssss11QQdk01", "mpyr S, #n, D", Some(emu_mul_n), MatchFilter::None),
    make_entry(
        "000000010100000111qqdk01",
        "mpyri #xxxx, S, D",
        Some(emu_mul_imm),
        MatchFilter::None,
    ),
    make_entry("000000000000000000000000", "nop", Some(emu_nop), MatchFilter::None),
    make_entry("0000000111011RRR0001d101", "norm Rn, D", Some(emu_norm), MatchFilter::None),
    make_entry("00001100000111100010sssD", "normf S, D", Some(emu_normf), MatchFilter::None),
    make_entry("0000000101iiiiii1000d010", "or #xx, D", Some(emu_or_imm), MatchFilter::None),
    make_entry("00000001010000001100d010", "or #xxxx, D", Some(emu_or_long), MatchFilter::None),
    make_entry("00000000iiiiiiii111110EE", "ori #xx, D", Some(emu_ori), MatchFilter::None),
    make_entry("000000000000000000000011", "pflush", Some(emu_nop), MatchFilter::None),
    make_entry("000000000000000000000001", "pflushun", Some(emu_nop), MatchFilter::None),
    make_entry("000000000000000000000010", "pfree", Some(emu_nop), MatchFilter::None),
    make_entry("0000101111MMMRRR10000001", "plock ea", Some(emu_pcache_ea), MatchFilter::A18),
    make_entry("000000000000000000001111", "plockr xxxx", Some(emu_pcache_rel), MatchFilter::None),
    make_entry("0000101011MMMRRR10000001", "punlock ea", Some(emu_pcache_ea), MatchFilter::A18),
    make_entry(
        "000000000000000000001110",
        "punlockr xxxx",
        Some(emu_pcache_rel),
        MatchFilter::None,
    ),
    make_entry("0000011001MMMRRR0S100000", "rep [X or Y]:ea", Some(emu_rep_ea), MatchFilter::A19),
    make_entry("0000011000aaaaaa0S100000", "rep [X or Y]:aa", Some(emu_rep_aa), MatchFilter::None),
    make_entry("00000110iiiiiiii1010hhhh", "rep #xxx", Some(emu_rep_imm), MatchFilter::None),
    make_entry("0000011011dddddd00100000", "rep S", Some(emu_rep_reg), MatchFilter::None),
    make_entry("000000000000000010000100", "reset", Some(emu_reset), MatchFilter::None),
    make_entry("000000000000000000000100", "rti", Some(emu_rti), MatchFilter::None),
    make_entry("000000000000000000001100", "rts", Some(emu_rts), MatchFilter::None),
    make_entry("000000000000000010000111", "stop", Some(emu_stop), MatchFilter::None),
    make_entry("0000000101iiiiii1000d100", "sub #xx, D", Some(emu_sub_imm), MatchFilter::None),
    make_entry("00000001010000001100d100", "sub #xxxx, D", Some(emu_sub_long), MatchFilter::None),
    make_entry("00000010CCCC00000JJJd000", "tcc S1, D1", Some(emu_tcc), MatchFilter::None),
    make_entry("00000011CCCC0ttt0JJJdTTT", "tcc S1,D2 S2,D2", Some(emu_tcc), MatchFilter::None),
    make_entry("00000010CCCC1ttt00000TTT", "tcc S2, D2", Some(emu_tcc), MatchFilter::None),
    make_entry("000000000000000000000110", "trap", None, MatchFilter::None),
    make_entry("00000000000000000001CCCC", "trapcc", None, MatchFilter::None),
    make_entry("0000101S11MMMRRR110i0000", "vsl", None, MatchFilter::MmmRrr),
    make_entry("000000000000000010000110", "wait", Some(emu_wait), MatchFilter::None),
];

/// Decodes a non-parallel 24-bit opcode (`< 0x100000`) to its index in `NONPARALLEL_OPCODES`,
/// or [`OPCACHE_UNDEFINED`] if no entry matches.
#[must_use]
pub fn lookup_opcode(op: u32) -> u16 {
    for (i, entry) in NONPARALLEL_OPCODES.iter().enumerate() {
        if (op & entry.mask) == entry.expected && entry.filter.matches(op) {
            return i as u16;
        }
    }
    OPCACHE_UNDEFINED
}

/// Executes a previously decoded non-parallel opcode index (`lookup_opcode`).
pub fn execute_nonparallel(dsp: &mut DspCore, op_idx: u16, periph: &mut dyn DspPeriph) {
    if let Some(entry) = NONPARALLEL_OPCODES.get(op_idx as usize) {
        if let Some(handler) = entry.handler {
            handler(dsp, periph);
        } else {
            log::debug!(
                target: "apu",
                "dsp: 0x{:04x}: 0x{:06x} unimplemented opcode {}",
                dsp.pc,
                dsp.cur_inst,
                entry.name
            );
            emu_undefined(dsp);
        }
    } else {
        emu_undefined(dsp);
    }
}

/// Number of entries in the non-parallel opcode table (for JIT recompiler introspection).
#[cfg(all(
    feature = "dsp-recompiler",
    any(
        all(target_arch = "x86_64", any(unix, windows)),
        all(
            target_arch = "aarch64",
            any(target_os = "macos", target_os = "linux", target_os = "android")
        )
    )
))]
#[must_use]
pub const fn opcode_count() -> usize {
    NONPARALLEL_OPCODES.len()
}

/// Returns the 24-bit pattern string for non-parallel opcode index `index`.
#[cfg(all(
    feature = "dsp-recompiler",
    any(
        all(target_arch = "x86_64", any(unix, windows)),
        all(
            target_arch = "aarch64",
            any(target_os = "macos", target_os = "linux", target_os = "android")
        )
    )
))]
#[must_use]
pub fn opcode_template(index: usize) -> Option<&'static str> {
    NONPARALLEL_OPCODES.get(index).map(|e| e.template)
}

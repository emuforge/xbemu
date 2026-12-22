//! Manual instruction verification suite and 300-program differential fuzzer shared by the
//! x86-64 and AArch64 DSP56300 JIT recompiler backends.

use super::cpu::{DspCore, DspPeriph, OPCACHE_EMPTY};
use super::rec::RecInner;
use super::rec_decode::{is_periph_x, pm_len};
use super::regs::{
    DSP_MIXBUFFER_SIZE, DSP_REG_A0, DSP_REG_A1, DSP_REG_A2, DSP_REG_B0, DSP_REG_B1, DSP_REG_B2,
    DSP_REG_M0, DSP_REG_MAX, DSP_REG_N0, DSP_REG_R0, DSP_REG_SR, DSP_REG_X0, DSP_REG_Y1, DSP_SR_S0,
    DSP_SR_SM_BIT, DSP_XRAM_SIZE, DSP_YRAM_SIZE,
};

struct Rng {
    s: u64,
}

impl Rng {
    fn next(&mut self) -> u32 {
        self.s ^= self.s << 13;
        self.s ^= self.s >> 7;
        self.s ^= self.s << 17;
        (self.s >> 11) as u32
    }

    fn below(&mut self, n: u32) -> u32 {
        if n == 0 { 0 } else { self.next() % n }
    }
}

struct FzPeriph {
    hash: u32,
}

impl DspPeriph for FzPeriph {
    fn read_peripheral(&mut self, _core: &mut DspCore, address: u32) -> u32 {
        address.wrapping_mul(2_654_435_761) & 0x00FF_FFFF
    }

    fn write_peripheral(&mut self, core: &mut DspCore, address: u32, value: u32) {
        self.hash = (self.hash ^ address).wrapping_mul(16_777_619);
        self.hash = (self.hash ^ value).wrapping_mul(16_777_619);
        if address == 0x00FF_FFC4 && (value & 1) != 0 {
            core.is_idle = true;
        }
    }
}

fn run_interp(core: &mut DspCore, save_cycles: &mut i32, cycles: i32, periph: &mut dyn DspPeriph) {
    *save_cycles = save_cycles.saturating_add(cycles);
    while *save_cycles > 0 {
        core.execute_instruction(periph);
        *save_cycles -= i32::from(core.instr_cycle);
        core.cycle_count = core.cycle_count.wrapping_add(1);
        if core.is_idle {
            break;
        }
    }
}

fn fz_word(g: &mut Rng, pc: u32, len: u32) -> (u32, u32, u32) {
    let mut nw = 1u32;
    let mut w2 = if g.below(4) != 0 { g.below(0x2000) } else { g.next() & 0x00FF_FFFF };
    let tgt = if g.below(8) != 0 { pc + 1 + g.below(len + 8 - pc) } else { g.below(len + 8) };
    let w = match g.below(32) {
        0 => 0x00_0000,
        1 => 0x0C_0000 | (tgt & 0xFFF),
        2 => 0x0E_0000 | (g.below(16) << 12) | (tgt & 0xFFF),
        3 => {
            let off = (tgt as i32) - (pc as i32);
            if !(-256..=255).contains(&off) {
                0
            } else {
                let x = (off as u32) & 0x1FF;
                let enc = (x & 0x1F) | ((x & 0x1E0) << 1);
                if g.below(2) != 0 {
                    0x05_0C00 | enc
                } else {
                    0x05_0400 | (g.below(16) << 12) | enc
                }
            }
        }
        4 => {
            const REGS: [u32; 12] = [4, 5, 6, 7, 14, 15, 16, 17, 18, 19, 24, 25];
            let reg = REGS[g.below(12) as usize];
            nw = 2;
            let b = g.below(24);
            match g.below(4) {
                0 => {
                    w2 = tgt;
                    0x0A_C000 | (reg << 8) | b
                }
                1 => {
                    w2 = tgt;
                    0x0A_C000 | (reg << 8) | 0x20 | b
                }
                2 => {
                    w2 = tgt.wrapping_sub(pc) & 0x00FF_FFFF;
                    0x0C_C000 | (reg << 8) | 0x80 | b
                }
                _ => {
                    w2 = tgt.wrapping_sub(pc) & 0x00FF_FFFF;
                    0x0C_C000 | (reg << 8) | 0xA0 | b
                }
            }
        }
        5 => {
            let xxx = g.below(128);
            0x02_0080
                | ((xxx >> 1) << 11)
                | ((xxx & 1) << 6)
                | (g.below(8) << 8)
                | (g.below(2) << 5)
                | (g.below(2) << 4)
                | g.below(16)
        }
        6 => 0x06_00A0 | (g.below(6) << 8),
        7 => {
            nw = 2;
            let n = g.below(5);
            if g.below(2) != 0 {
                w2 = 2 + g.below(6);
                0x06_0090 | (n << 8)
            } else {
                w2 = (pc + 2 + g.below(6)) & 0xFFFF;
                0x06_0080 | (n << 8)
            }
        }
        8 => {
            if g.below(2) != 0 {
                0x00_000C
            } else {
                0x0D_0000 | (tgt & 0xFFF)
            }
        }
        9 => 0x05_00A0 | (g.below(256) << 8) | g.below(32),
        10 | 11 => {
            const OPS: [u32; 5] = [0, 4, 5, 6, 2];
            let op = OPS[g.below(5) as usize];
            let d = g.below(2);
            if g.below(2) != 0 {
                nw = 2;
                w2 = g.next() & 0x00FF_FFFF;
                0x01_40C0 | (d << 3) | op
            } else {
                0x01_4080 | (g.below(64) << 8) | (d << 3) | op
            }
        }
        12 => {
            let ee = g.below(3);
            let mut v = g.next() & 0xFF;
            if ee == 0 && g.below(4) != 0 {
                v = if g.below(2) != 0 { v & 0x0C } else { v | 0xA3 };
            }
            (if g.below(2) != 0 { 0x00_00F8 } else { 0x00_00B8 }) | (v << 8) | ee
        }
        13 => match g.below(3) {
            0 => {
                0x04_0000
                    | (g.below(8) << 11)
                    | (g.below(8) << 8)
                    | (g.below(16) << 4)
                    | g.below(16)
            }
            1 => 0x04_4000 | (g.below(4) << 11) | (g.below(8) << 8) | g.below(32),
            _ => {
                (if g.below(2) != 0 { 0x0C_1D00 } else { 0x0C_1C00 })
                    | (g.below(2) << 7)
                    | (g.below(64) << 1)
                    | g.below(2)
            }
        },
        14 => 0x0C_1FF0 | (g.below(8) << 1) | g.below(2),
        15 => {
            let wr = g.below(2);
            let pp = g.below(64);
            match g.below(3) {
                0 => {
                    let mm = if g.below(2) != 0 {
                        (4 << 3) | g.below(8)
                    } else {
                        (g.below(4) << 3) | g.below(8)
                    };
                    0x08_0080
                        | (g.below(2) << 16)
                        | (wr << 15)
                        | 0x4000
                        | (mm << 8)
                        | (g.below(2) << 6)
                        | pp
                }
                1 => {
                    let mm = (g.below(4) << 3) | g.below(8);
                    0x07_0000 | (wr << 15) | 0x4000 | (mm << 8) | (g.below(2) << 6) | pp
                }
                _ => {
                    const REGS: [u32; 10] = [4, 5, 6, 7, 14, 15, 16, 17, 24, 25];
                    0x08_4000
                        | (g.below(2) << 16)
                        | (wr << 15)
                        | (REGS[g.below(10) as usize] << 8)
                        | pp
                }
            }
        }
        16 => 0x20_2000 | (g.below(2) << 12) | (g.below(16) << 8) | g.below(256),
        17 => {
            let d = g.below(2);
            let r3 = 2 + g.below(6);
            let q3 = 2 + g.below(6);
            match g.below(16) {
                0 => 0x01_4082 | (g.below(64) << 8) | (d << 3) | g.below(2),
                1 => {
                    nw = 2;
                    w2 = g.next() & 0x00FF_FFFF;
                    (0x01_40CB & !8u32) | (d << 3)
                }
                2 => 0x0C_1E80 | (g.below(2) << 6) | (g.below(32) << 1) | d,
                3 => 0x0C_1E10 | (g.below(2) << 5) | (r3 << 1) | d,
                4 => 0x0C_1E40 | (g.below(2) << 5) | (g.below(2) << 4) | (r3 << 1) | d,
                5 => 0x0C_1E00 | (g.below(2) << 1) | d,
                6 => 0x0C_1E20 | (r3 << 1) | d,
                7 => 0x0C_1B80 | (r3 << 1) | d,
                8 => 0x0C_1B00 | (q3 << 4) | (r3 << 1) | d,
                9 => 0x0C_1A00 | (g.below(2) << 7) | (g.below(2) << 4) | (r3 << 1) | d,
                10 => 0x01_00C0 | (g.below(32) << 8) | g.below(64),
                11 => {
                    nw = 2;
                    w2 = g.next() & 0x00FF_FFFF;
                    0x01_41C0 | (g.below(16) << 2) | (1 + g.below(3))
                }
                12 => 0x01_2680 | (g.below(2) << 8) | g.below(128),
                13 => {
                    let ss = g.below(3);
                    0x01_2480 | (u32::from(ss != 0) << 8) | (u32::from(ss == 2) << 6) | g.below(64)
                }
                14 => {
                    0x02_0000
                        | (g.below(16) << 12)
                        | if g.below(2) != 0 {
                            0x800 | (g.below(8) << 8) | g.below(8)
                        } else {
                            (8 + g.below(8)) << 3
                        }
                }
                _ => {
                    nw = 2;
                    w2 = g.below(0x40);
                    0x0B_7080 | (g.below(8) << 8) | (g.below(2) << 6) | (4 + g.below(12))
                }
            }
        }
        _ => {
            let mut w = 0x10_0000 | (g.next() & 0x00EF_FFFF);
            if (g.next() & 3) == 0 {
                w = (w & 0x00FF_FF00) | (0x80 + g.below(0x80));
            }
            nw = pm_len(w);
            if nw == 2 && g.below(4) == 0 {
                w2 = 0x00FF_FFC0 + g.below(64);
            } else if nw == 2 && is_periph_x(w2) {
                w2 &= 0xFFFF;
            }
            w
        }
    };
    (w, w2, nw)
}

fn fz_equal(a: &DspCore, b: &DspCore) -> Result<(), String> {
    if a.pc != b.pc {
        return Err(format!("pc {:x} {:x}", a.pc, b.pc));
    }
    for i in 0..DSP_REG_MAX {
        if a.registers[i] != b.registers[i] {
            return Err(format!("reg {i:02x}: {:06x} {:06x}", a.registers[i], b.registers[i]));
        }
    }
    if a.stack != b.stack {
        return Err("stack".to_string());
    }
    if a.sr_ext != b.sr_ext {
        return Err(format!("sr_ext {:06x} {:06x}", a.sr_ext, b.sr_ext));
    }
    for i in 0..DSP_XRAM_SIZE {
        if a.xram[i] != b.xram[i] {
            return Err(format!("x:{i:04x} {:06x} {:06x}", a.xram[i], b.xram[i]));
        }
    }
    for i in 0..DSP_YRAM_SIZE {
        if a.yram[i] != b.yram[i] {
            return Err(format!("y:{i:04x} {:06x} {:06x}", a.yram[i], b.yram[i]));
        }
    }
    for i in 0..DSP_MIXBUFFER_SIZE {
        if a.mixbuffer[i] != b.mixbuffer[i] {
            return Err(format!("mix:{i:04x}"));
        }
    }
    if a.loop_rep != b.loop_rep || a.pc_on_rep != b.pc_on_rep {
        return Err("rep".to_string());
    }
    if a.is_idle != b.is_idle {
        return Err("idle".to_string());
    }
    if a.interrupt_state != b.interrupt_state
        || a.interrupt_counter != b.interrupt_counter
        || a.interrupt_pipeline_count != b.interrupt_pipeline_count
        || a.interrupt_is_pending != b.interrupt_is_pending
    {
        return Err(format!(
            "interrupts (state {} {}, pending {} {})",
            a.interrupt_state, b.interrupt_state, a.interrupt_counter, b.interrupt_counter
        ));
    }
    Ok(())
}

struct MTest {
    what: &'static str,
    w: u32,
    w2: u32,
    inputs: &'static [(u32, u32)],
    outputs: &'static [(u32, u32, u32)],
}

const M_X0: u32 = DSP_REG_X0 as u32;
const M_Y1: u32 = DSP_REG_Y1 as u32;
const M_A0: u32 = DSP_REG_A0 as u32;
const M_B0: u32 = DSP_REG_B0 as u32;
const M_A2: u32 = DSP_REG_A2 as u32;
const M_B2: u32 = DSP_REG_B2 as u32;
const M_A1: u32 = DSP_REG_A1 as u32;
const M_B1: u32 = DSP_REG_B1 as u32;
const M_R0: u32 = DSP_REG_R0 as u32;
const M_R1: u32 = (DSP_REG_R0 + 1) as u32;
const M_R2: u32 = (DSP_REG_R0 + 2) as u32;
const M_SR: u32 = DSP_REG_SR as u32;
const M_PC: u32 = 0x2000;
const M_X: u32 = 0x1000;
const M_EXT: u32 = 0x3000;
const SM: u32 = DSP_SR_SM_BIT;
const FC: u32 = 1;
const FV: u32 = 2;
const FZ: u32 = 4;
const FN: u32 = 8;
const FU: u32 = 0x10;
const FE: u32 = 0x20;
const FL: u32 = 0x40;
const M24: u32 = 0x00FF_FFFF;
const M8: u32 = 0xFF;

const K_MTESTS: &[MTest] = &[
    MTest {
        what: "clb b,a (example)",
        w: 0x0C_1E02,
        w2: 0,
        inputs: &[(M_B2, 0xF8), (M_B1, 0xC5_4A91)],
        outputs: &[(M_A2, 0, M8), (M_A1, 4, M24), (M_A0, 0, M24), (M_SR, 0, FN | FZ | FV)],
    },
    MTest {
        what: "clb a,b (normf example)",
        w: 0x0C_1E01,
        w2: 0,
        inputs: &[(M_A2, 0x20)],
        outputs: &[(M_B2, 0, M8), (M_B1, 7, M24), (M_B0, 0, M24)],
    },
    MTest {
        what: "normf b1,a (example)",
        w: 0x0C_1E26,
        w2: 0,
        inputs: &[(M_A2, 0x20), (M_B1, 7)],
        outputs: &[(M_A2, 0, M8), (M_A1, 0x40_0000, M24), (M_A0, 0, M24), (M_SR, 0, FV)],
    },
    MTest {
        what: "normf x0,a (-2: asl 2)",
        w: 0x0C_1E28,
        w2: 0,
        inputs: &[(M_A1, 0x10_0000), (M_X0, 0xFF_FFFE)],
        outputs: &[(M_A2, 0, M8), (M_A1, 0x40_0000, M24), (M_SR, 0, FV)],
    },
    MTest {
        what: "lsl #7,a (example)",
        w: 0x0C_1E8E,
        w2: 0,
        inputs: &[(M_A1, 0x98_CA91), (M_SR, FC)],
        outputs: &[(M_A1, 0x65_4880, M24), (M_SR, 0, FC | FV)],
    },
    MTest {
        what: "lsl #0,a",
        w: 0x0C_1E80,
        w2: 0,
        inputs: &[(M_SR, FC)],
        outputs: &[(M_A1, 0, M24), (M_SR, FZ, FC | FZ | FN | FV)],
    },
    MTest {
        what: "lsr x0,b (example)",
        w: 0x0C_1E39,
        w2: 0,
        inputs: &[(M_B1, 0xF0_7C1F), (M_X0, 3)],
        outputs: &[(M_B1, 0x1E_0F83, M24), (M_SR, FC, FC | FN | FV)],
    },
    MTest {
        what: "lsr #4,a",
        w: 0x0C_1EC8,
        w2: 0,
        inputs: &[(M_A1, 0x00_0018)],
        outputs: &[(M_A1, 1, M24), (M_SR, FC, FC | FN | FZ)],
    },
    MTest {
        what: "merge x0,b (example)",
        w: 0x0C_1B89,
        w2: 0,
        inputs: &[(M_X0, 0x00_0AA2), (M_B1, 0x00_0883)],
        outputs: &[(M_B1, 0xAA_2883, M24), (M_SR, FN, FN | FZ | FV)],
    },
    MTest {
        what: "extract b1,a,a (example)",
        w: 0x0C_1A06,
        w2: 0,
        inputs: &[(M_B1, 0x00_500B), (M_A0, 0x00_A800)],
        outputs: &[
            (M_A2, 0xFF, M8),
            (M_A1, 0xFF_FFFF, M24),
            (M_A0, 0xFF_FFF5, M24),
            (M_SR, 0, FV | FC),
        ],
    },
    MTest {
        what: "extractu b1,a,a (example)",
        w: 0x0C_1A86,
        w2: 0,
        inputs: &[(M_B1, 0x00_700B), (M_A0, 0x03_A800)],
        outputs: &[(M_A2, 0, M8), (M_A1, 0, M24), (M_A0, 0x75, M24)],
    },
    MTest {
        what: "insert b1,x0,a (example)",
        w: 0x0C_1B46,
        w2: 0,
        inputs: &[(M_B1, 0x00_500A), (M_X0, 0x00_0012)],
        outputs: &[(M_A2, 0, M8), (M_A1, 0, M24), (M_A0, 0x00_4800, M24)],
    },
    MTest {
        what: "rol a (c in)",
        w: 0x20_0037,
        w2: 0,
        inputs: &[(M_A1, 0x80_0000), (M_SR, FC)],
        outputs: &[(M_A1, 0x00_0001, M24), (M_SR, FC, FC | FN | FZ | FV)],
    },
    MTest {
        what: "ror a (c out)",
        w: 0x20_0027,
        w2: 0,
        inputs: &[(M_A1, 0x00_0001)],
        outputs: &[(M_A1, 0, M24), (M_SR, FC | FZ, FC | FN | FZ | FV)],
    },
    MTest {
        what: "ror a (c in)",
        w: 0x20_0027,
        w2: 0,
        inputs: &[(M_A1, 0x00_0002), (M_SR, FC)],
        outputs: &[(M_A1, 0x80_0001, M24), (M_SR, FN, FC | FN | FZ | FV)],
    },
    MTest {
        what: "maxm a,b (moved)",
        w: 0x20_0015,
        w2: 0,
        inputs: &[(M_A2, 0xFF), (M_A1, 0xFF_FFFF), (M_B0, 0x80_0000)],
        outputs: &[(M_B2, 0xFF, M8), (M_B1, 0xFF_FFFF, M24), (M_B0, 0, M24), (M_SR, 0, FC)],
    },
    MTest {
        what: "maxm a,b (kept)",
        w: 0x20_0015,
        w2: 0,
        inputs: &[(M_A1, 0x00_0001), (M_B1, 0x00_0002)],
        outputs: &[(M_B1, 2, M24), (M_SR, FC, FC)],
    },
    MTest {
        what: "rnd a (overflow)",
        w: 0x20_0011,
        w2: 0,
        inputs: &[(M_A2, 0x7F), (M_A1, 0xFF_FFFF), (M_A0, 0x80_0000)],
        outputs: &[
            (M_A2, 0x80, M8),
            (M_A1, 0, M24),
            (M_A0, 0, M24),
            (M_SR, FV | FL | FN, FV | FL | FN),
        ],
    },
    MTest {
        what: "rnd a (no overflow clears V)",
        w: 0x20_0011,
        w2: 0,
        inputs: &[(M_A1, 0x12_3456), (M_A0, 0x40_0000), (M_SR, FV)],
        outputs: &[(M_A1, 0x12_3456, M24), (M_A0, 0, M24), (M_SR, 0, FV)],
    },
    MTest {
        what: "macr x0,x0,a (round overflows)",
        w: 0x20_0083,
        w2: 0,
        inputs: &[(M_A2, 0x7F), (M_A1, 0xFF_FFFF), (M_A0, 0x80_0000)],
        outputs: &[(M_A2, 0x80, M8), (M_A1, 0, M24), (M_SR, FV | FL, FV | FL)],
    },
    MTest {
        what: "ifeq add x0,a (true)",
        w: 0x20_2A40,
        w2: 0,
        inputs: &[(M_X0, 0x10_0000), (M_SR, FZ)],
        outputs: &[(M_A1, 0x10_0000, M24), (M_A2, 0, M8), (M_SR, FZ, 0xFF)],
    },
    MTest {
        what: "ifeq.u add x0,a (true)",
        w: 0x20_3A40,
        w2: 0,
        inputs: &[(M_X0, 0x10_0000), (M_SR, FZ)],
        outputs: &[(M_A1, 0x10_0000, M24), (M_SR, FU, 0xFF)],
    },
    MTest {
        what: "ifne add x0,a (false)",
        w: 0x20_2240,
        w2: 0,
        inputs: &[(M_X0, 0x10_0000), (M_SR, FZ)],
        outputs: &[(M_A1, 0, M24), (M_SR, FZ, 0xFF)],
    },
    MTest {
        what: "tcc r1,r2",
        w: 0x02_0902,
        w2: 0,
        inputs: &[(M_R1, 0x123), (M_A1, 5), (M_B1, 0x77)],
        outputs: &[(M_R2, 0x123, 0xFFFF), (M_A1, 5, M24)],
    },
    MTest {
        what: "mpy y1,#3,a",
        w: 0x01_03C0,
        w2: 0,
        inputs: &[(M_Y1, 0x40_0000)],
        outputs: &[(M_A2, 0, M8), (M_A1, 0x08_0000, M24), (M_A0, 0, M24)],
    },
    MTest {
        what: "mac x0,#1,b",
        w: 0x01_01DA,
        w2: 0,
        inputs: &[(M_X0, 0x20_0000), (M_B1, 0x10_0000)],
        outputs: &[(M_B2, 0, M8), (M_B1, 0x20_0000, M24), (M_B0, 0, M24)],
    },
    MTest {
        what: "dmacss x0,x0,a",
        w: 0x01_2480,
        w2: 0,
        inputs: &[(M_A1, 0x00_0001)],
        outputs: &[(M_A2, 0, M8), (M_A1, 0, M24), (M_A0, 1, M24)],
    },
    MTest {
        what: "jclr #20,x0 (clear: jumps)",
        w: 0x0A_C414,
        w2: 0x40,
        inputs: &[(M_X0, 0x0F_FFFF)],
        outputs: &[(M_PC, 0x40, 0xFFFF)],
    },
    MTest {
        what: "jclr #20,x0 (set: goes on)",
        w: 0x0A_C414,
        w2: 0x40,
        inputs: &[(M_X0, 0x10_0000)],
        outputs: &[(M_PC, 2, 0xFFFF)],
    },
    MTest {
        what: "move x:(r0+5),a",
        w: 0x0A_70CE,
        w2: 5,
        inputs: &[(M_R0, 0x10), (M_X | 0x15, 0x12_3456)],
        outputs: &[(M_A2, 0, M8), (M_A1, 0x12_3456, M24), (M_A0, 0, M24), (M_PC, 2, 0xFFFF)],
    },
    MTest {
        what: "norm r0,a (c kept)",
        w: 0x01_D815,
        w2: 0,
        inputs: &[(M_A1, 0x20_0000), (M_R0, 0x1000), (M_SR, FC | FU)],
        outputs: &[(M_A1, 0x40_0000, M24), (M_R0, 0x0FFF, 0xFFFF), (M_SR, FC, FC | FV)],
    },
    MTest {
        what: "bclr #3,sr (c kept)",
        w: 0x0A_F943,
        w2: 0,
        inputs: &[(M_SR, FC | FN)],
        outputs: &[(M_SR, FC, FC | FN)],
    },
    MTest {
        what: "movec x0,sr (s kept)",
        w: 0x04_C4B9,
        w2: 0,
        inputs: &[(M_X0, 0x00_0081)],
        outputs: &[(M_SR, 0x81, 0xFF)],
    },
    MTest {
        what: "sm: add x0,a saturates",
        w: 0x20_0040,
        w2: 0,
        inputs: &[(M_EXT, SM), (M_A1, 0x60_0000), (M_X0, 0x40_0000)],
        outputs: &[
            (M_A2, 0, M8),
            (M_A1, 0x7F_FFFF, M24),
            (M_A0, 0xFF_FFFF, M24),
            (M_SR, FV | FL, FV | FL | FE | FN),
        ],
    },
    MTest {
        what: "sm: add x0,a negative",
        w: 0x20_0040,
        w2: 0,
        inputs: &[(M_EXT, SM), (M_A2, 0xFF), (M_A1, 0xA0_0000), (M_X0, 0xC0_0000)],
        outputs: &[
            (M_A2, 0xFF, M8),
            (M_A1, 0x80_0000, M24),
            (M_A0, 0, M24),
            (M_SR, FV | FL | FN, FV | FL | FN | FE),
        ],
    },
    MTest {
        what: "sm off: add x0,a doesn't",
        w: 0x20_0040,
        w2: 0,
        inputs: &[(M_A1, 0x60_0000), (M_X0, 0x40_0000)],
        outputs: &[(M_A2, 0, M8), (M_A1, 0xA0_0000, M24), (M_SR, FE, FV | FE)],
    },
    MTest {
        what: "sm: bits 55 48 47 alike stay",
        w: 0x20_0040,
        w2: 0,
        inputs: &[(M_EXT, SM), (M_A2, 0x7E)],
        outputs: &[(M_A2, 0x7E, M8), (M_SR, 0, FV)],
    },
    MTest {
        what: "sm: macr rounds the constant",
        w: 0x20_0083,
        w2: 0,
        inputs: &[(M_EXT, SM), (M_A1, 0x70_0000), (M_X0, 0x40_0000)],
        outputs: &[(M_A2, 0, M8), (M_A1, 0x7F_FFFF, M24), (M_A0, 0, M24), (M_SR, FV | FL, FV | FL)],
    },
    MTest {
        what: "sm: tfr a,b doesn't",
        w: 0x20_0009,
        w2: 0,
        inputs: &[(M_EXT, SM), (M_A1, 0xA0_0000)],
        outputs: &[(M_B2, 0, M8), (M_B1, 0xA0_0000, M24)],
    },
    MTest {
        what: "sm: cmp x0,a sets V",
        w: 0x20_0045,
        w2: 0,
        inputs: &[(M_EXT, SM), (M_A1, 0x70_0000), (M_X0, 0x90_0000)],
        outputs: &[(M_A1, 0x70_0000, M24), (M_SR, FV | FL, FV | FL | FN)],
    },
    MTest {
        what: "movec #$10,sr: sm off",
        w: 0x05_10B9,
        w2: 0,
        inputs: &[(M_EXT, SM)],
        outputs: &[(M_EXT, 0, 0x00FF_FFFF)],
    },
    MTest {
        what: "or #$21,a",
        w: 0x01_6182,
        w2: 0,
        inputs: &[(M_A1, 0x80_0000)],
        outputs: &[(M_A1, 0x80_0021, M24), (M_SR, FN, FN | FZ | FV)],
    },
    MTest {
        what: "eor #$ffffff,b",
        w: 0x01_40CB,
        w2: 0x00FF_FFFF,
        inputs: &[(M_B1, 0x0F_0F0F)],
        outputs: &[(M_B1, 0xF0_F0F0, M24), (M_SR, FN, FN | FZ | FV)],
    },
];

fn manual_tests(rec: &mut RecInner) -> u32 {
    let mut bad = 0u32;
    let mut ref_core = DspCore::new(true);
    let mut jit_core = DspCore::new(true);
    let mut periph = FzPeriph { hash: 0 };
    let mut pram_gen = 1u32;

    for t in K_MTESTS {
        ref_core.reset();
        let mut init = ref_core.clone();
        init.is_gp = true;
        init.pram.fill(0x0A_8420); // bset #0,x:$ffffc4
        init.pram[0] = t.w;
        init.pram[1] = t.w2;
        init.pram_opcache.fill(OPCACHE_EMPTY);
        init.xram.fill(0);
        init.yram.fill(0);
        for &(reg, val) in t.inputs {
            if reg == M_EXT {
                init.sr_ext = val;
            } else if (reg & M_X) != 0 {
                init.xram[(reg & 0xFFF) as usize] = val;
            } else {
                init.registers[reg as usize] = val;
            }
        }
        init.is_idle = false;
        pram_gen = pram_gen.wrapping_add(1);
        init.pram_gen = pram_gen;

        for side in 0..2 {
            let mut save_cycles = 0i32;
            let core: &mut DspCore = if side != 0 {
                *jit_core = (*init).clone();
                rec.set_test_mode(1, true, false);
                rec.reset(jit_core.pram_gen, &jit_core.pram);
                rec.run(&mut jit_core, &mut save_cycles, 1, &mut periph);
                rec.set_test_mode(64, false, false);
                rec.reset(jit_core.pram_gen, &jit_core.pram);
                &mut jit_core
            } else {
                *ref_core = (*init).clone();
                run_interp(&mut ref_core, &mut save_cycles, 1, &mut periph);
                &mut ref_core
            };
            for &(out_reg, expected, mask) in t.outputs {
                let got = if out_reg == M_PC {
                    core.pc
                } else if out_reg == M_EXT {
                    core.sr_ext
                } else {
                    core.registers[out_reg as usize]
                };
                if (got & mask) != expected {
                    log::error!(
                        target: "apu",
                        "dsp manual test {}: {} gave reg {:02x} = {:06x} (mask {:06x}), expected {:06x}",
                        t.what,
                        if side != 0 { "recompiler" } else { "interpreter" },
                        out_reg,
                        got & mask,
                        mask,
                        expected
                    );
                    bad += 1;
                }
            }
        }
    }
    log::info!(
        target: "apu",
        "dsp manual tests: {}, {} checks failed",
        K_MTESTS.len(),
        bad
    );
    bad
}

fn step_compare(rec: &mut RecInner, init: &DspCore) {
    let mut ref_core = Box::new(init.clone());
    let mut jit_core = Box::new(init.clone());
    jit_core.pram_gen = init.pram_gen.wrapping_add(7);
    let mut periph_ref = FzPeriph { hash: 0 };
    let mut periph_jit = FzPeriph { hash: 0 };

    rec.set_test_mode(1, true, false);
    rec.reset(jit_core.pram_gen, &jit_core.pram);
    for step in 0..200_000u32 {
        if ref_core.is_idle {
            break;
        }
        let before_pc = ref_core.pc;
        let before_w0 = ref_core.pram[(before_pc & 0xFFF) as usize];
        let before_w1 = ref_core.pram[((before_pc + 1) & 0xFFF) as usize];
        let before_sr = ref_core.registers[DSP_REG_SR];
        let mut sc = 0i32;
        run_interp(&mut ref_core, &mut sc, 1, &mut periph_ref);
        let mut sc_j = 0i32;
        rec.run(&mut jit_core, &mut sc_j, 1, &mut periph_jit);
        if let Err(why) = fz_equal(&ref_core, &jit_core) {
            log::error!(
                target: "apu",
                "dsp rec selftest: step {step} at p:{before_pc:04x} {before_w0:06x} {before_w1:06x} (sr {before_sr:04x}): {why}"
            );
            break;
        }
    }
    rec.set_test_mode(64, false, false);
    rec.reset(jit_core.pram_gen, &jit_core.pram);

    let mut mb = 2usize;
    while mb <= 64 {
        rec.set_test_mode(mb, false, true);
        *ref_core = init.clone();
        *jit_core = init.clone();
        jit_core.pram_gen = init.pram_gen.wrapping_add(9 + mb as u32);
        rec.reset(jit_core.pram_gen, &jit_core.pram);
        let mut found = false;
        for run in 0..20_000u32 {
            if ref_core.is_idle || jit_core.is_idle {
                break;
            }
            let before_pc = jit_core.pc;
            let before_sr = jit_core.registers[DSP_REG_SR];
            let c0 = jit_core.cycle_count;
            let mut sc_j = 0i32;
            rec.run(&mut jit_core, &mut sc_j, (2 * (mb - 1)) as i32, &mut periph_jit);
            let n = jit_core.cycle_count.wrapping_sub(c0);
            for _ in 0..n {
                if ref_core.is_idle {
                    break;
                }
                ref_core.execute_instruction(&mut periph_ref);
                ref_core.cycle_count = ref_core.cycle_count.wrapping_add(1);
            }
            if let Err(why) = fz_equal(&ref_core, &jit_core) {
                log::error!(
                    target: "apu",
                    "dsp rec selftest: blocks of {mb}: run {run} from p:{before_pc:04x} ({n} words, sr {before_sr:04x}): {why}"
                );
                found = true;
                break;
            }
        }
        if found {
            break;
        }
        mb *= 2;
    }
    rec.set_test_mode(64, false, false);
}

pub(crate) fn rec_selftest(programs: u32, seed: u32) -> Option<u32> {
    let mut ref_core = DspCore::new(true);
    let mut jit_core = DspCore::new(true);
    let mut rec = RecInner::new(jit_core.pram_gen, &jit_core.pram)?;
    let mut bad = manual_tests(&mut rec);

    let mut g = Rng { s: 0x9E37_79B9_7F4A_7C15u64 ^ u64::from(seed) };
    let mut ran = 0u32;
    let mut capped = 0u32;
    let mut gen_counter = jit_core.pram_gen.wrapping_add(100);

    for prog in 0..programs {
        ref_core.reset();
        let mut init = ref_core.clone();
        init.is_gp = true;
        let len = 8 + g.below(48);
        init.pram.fill(0x0A_8420); // bset #0,x:$ffffc4
        let mut pc = 0u32;
        while pc < len {
            let (w, w2, nw) = fz_word(&mut g, pc, len);
            init.pram[pc as usize] = w;
            if nw == 2 && pc + 1 < len {
                init.pram[(pc + 1) as usize] = w2;
            }
            pc += nw;
        }
        init.pram_opcache.fill(OPCACHE_EMPTY);
        for reg in &mut init.registers[4..0x10] {
            *reg = g.next() & 0x00FF_FFFF;
        }
        init.registers[DSP_REG_A2] &= 0xFF;
        init.registers[DSP_REG_B2] &= 0xFF;
        if g.below(4) == 0 {
            init.registers[DSP_REG_A2] = if g.below(2) != 0 { 0 } else { 0xFF };
        }
        if g.below(4) == 0 {
            init.registers[DSP_REG_B2] = if g.below(2) != 0 { 0 } else { 0xFF };
        }
        for i in 0..8 {
            init.registers[DSP_REG_R0 + i] = if g.below(3) != 0 {
                g.below(0x900)
            } else if g.below(2) != 0 {
                0xBF0 + g.below(0x420)
            } else {
                g.next() & 0xFFFF
            };
            init.registers[DSP_REG_N0 + i] =
                if g.below(2) != 0 { g.below(8) } else { g.next() & 0xFFFF };
            let m = g.below(8);
            init.registers[DSP_REG_M0 + i] = if m < 5 {
                0xFFFF
            } else if m == 5 {
                g.below(64)
            } else if m == 6 {
                0
            } else {
                g.next() & 0xFFFF
            };
        }
        init.registers[DSP_REG_SR] = g.next() & 0x7F;
        init.sr_ext = if g.below(2) != 0 { DSP_SR_SM_BIT } else { 0 };
        if g.below(2) != 0 {
            init.registers[DSP_REG_SR] |= g.below(4) << DSP_SR_S0;
        }
        for slot in &mut init.xram {
            *slot = g.next() & 0x00FF_FFFF;
        }
        for slot in &mut init.yram {
            *slot = g.next() & 0x00FF_FFFF;
        }
        for slot in &mut init.mixbuffer {
            *slot = g.next() & 0x00FF_FFFF;
        }
        init.is_idle = false;
        gen_counter = gen_counter.wrapping_add(1);
        init.pram_gen = gen_counter;

        *ref_core = (*init).clone();
        *jit_core = (*init).clone();

        let mut periph_ref = FzPeriph { hash: 0 };
        let mut sc_ref = 0i32;
        run_interp(&mut ref_core, &mut sc_ref, 40_000, &mut periph_ref);
        if !ref_core.is_idle {
            capped += 1;
            continue;
        }

        let mut periph_jit = FzPeriph { hash: 0 };
        let mut sc_jit = 0i32;
        rec.run(&mut jit_core, &mut sc_jit, 40_000, &mut periph_jit);
        ran += 1;

        let mut diff = fz_equal(&ref_core, &jit_core);
        if diff.is_ok() && periph_ref.hash != periph_jit.hash {
            diff = Err("peripheral writes".to_string());
        }
        if let Err(why) = diff {
            if bad < 12 {
                step_compare(&mut rec, &init);
                log::error!(target: "apu", "dsp rec selftest: program {prog} differs: {why}");
            }
            bad += 1;
        }
    }
    log::info!(
        target: "apu",
        "dsp rec selftest: {ran} programs compared, {bad} differ ({capped} past cap)"
    );
    Some(bad)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_manual_instruction_tests_pass_on_interp_and_jit() {
        let core = DspCore::new(true);
        let mut rec = RecInner::new(core.pram_gen, &core.pram)
            .expect("JIT code memory allocation should succeed on test host");
        assert_eq!(manual_tests(&mut rec), 0);
    }

    #[test]
    fn differential_selftest_300_programs_zero_diffs() {
        assert_eq!(rec_selftest(300, 1), Some(0));
    }
}

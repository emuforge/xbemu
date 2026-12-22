//! Shared DSP56300 instruction decoder, flag-liveness metadata, and runtime context
//! used by both the x86-64 and AArch64 JIT backends.

use std::mem::offset_of;
use std::ptr;
use std::sync::OnceLock;

use super::cpu::{DspCore, DspPeriph, OPCACHE_UNDEFINED};
use super::emu;
use super::regs::{
    DSP_PERIPH_BASE, DSP_PRAM_SIZE, DSP_REG_A0, DSP_REG_A1, DSP_REG_A2, DSP_REG_B0, DSP_REG_B1,
    DSP_REG_B2, DSP_REG_R0, DSP_REG_SR, DSP_SPACE_X, DSP_SPACE_Y, DSP_SR_LF, DSP_SR_S0, DSP_SR_T,
};

/// Checks `XBASED_DSP_REC` once; enabled by default unless set to `"0"`.
pub(crate) fn rec_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("XBASED_DSP_REC").map(|v| v != "0").unwrap_or(true))
}

/// Compile-time cap per GP frame in nanoseconds (`XBASED_DSP_COMPILE_CAP_US`, default 250 us).
pub(super) fn compile_cap_ns() -> u64 {
    static CAP_NS: OnceLock<u64> = OnceLock::new();
    *CAP_NS.get_or_init(|| {
        let us = std::env::var("XBASED_DSP_COMPILE_CAP_US")
            .ok()
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(250);
        if us <= 0 { 0 } else { (us as u64).saturating_mul(1000) }
    })
}

// ---- OS Executable Memory Allocation ----

pub(super) const F_C: u8 = 1;
pub(super) const F_V: u8 = 2;
pub(super) const F_Z: u8 = 4;
pub(super) const F_N: u8 = 8;
pub(super) const F_U: u8 = 0x10;
pub(super) const F_E: u8 = 0x20;
pub(super) const F_L: u8 = 0x40;
pub(super) const F_ALL: u8 = 0x3F;

pub(super) const SR_LF: u32 = 1 << DSP_SR_LF;
pub(super) const SR_GUARD: u32 = 1 << DSP_SR_T;

pub(super) const OFF_PC: i32 = offset_of!(DspCore, pc) as i32;
pub(super) const OFF_XRAM: i32 = offset_of!(DspCore, xram) as i32;
pub(super) const OFF_YRAM: i32 = offset_of!(DspCore, yram) as i32;
pub(super) const OFF_MIX: i32 = offset_of!(DspCore, mixbuffer) as i32;
pub(super) const OFF_SSH: i32 = offset_of!(DspCore, stack) as i32;
pub(super) const OFF_SSL: i32 = (offset_of!(DspCore, stack) + 16 * 4) as i32;

#[inline]
pub(super) const fn roff(idx: usize) -> i32 {
    (offset_of!(DspCore, registers) + 4 * idx) as i32
}

#[inline]
pub(super) fn scale_of(sr: u32) -> usize {
    ((sr >> DSP_SR_S0) & 3) as usize
}

/// Block specialization mode: bits 1:0 = `S1:S0`, bit 2 = `SM`.
#[inline]
pub(super) fn mode_of(core: &DspCore) -> usize {
    scale_of(core.registers[DSP_REG_SR]) | (((core.sr_ext >> 18) & 4) as usize)
}

#[inline]
pub(super) const fn is_periph_x(addr: u32) -> bool {
    addr >= DSP_PERIPH_BASE
}

#[inline]
pub(super) const fn sext(bits: u32, v: u32) -> i32 {
    let s = 32 - bits;
    ((v << s) as i32) >> s
}

// ---- Shared Runtime Context (r15) ----

pub(super) type EnterFn = unsafe extern "C" fn(*mut DspCore, *const u8, i64, *mut Ctx) -> i64;

/// State shared between JIT code and Rust `extern "C"` helpers via register `r15`.
#[repr(C)]
pub(super) struct Ctx {
    pub(super) rec: *mut (),
    pub(super) core: *mut DspCore,
    /// Points to a stack-local `*mut dyn DspPeriph` fat pointer during `RecInner::run`.
    pub(super) periph_slot: *mut (),
    pub(super) patch_site: *mut u8,
    pub(super) native_irq: i32,
    /// Precomputed E, U, and N flags by scaling mode (`0..4`) and `(val >> 53)` (`0..2048`).
    pub(super) eun: [[u8; 2048]; 4],
}

pub(super) const OFF_EUN: i32 = offset_of!(Ctx, eun) as i32;

impl Ctx {
    pub(super) fn new() -> Self {
        let mut ctx = Self {
            rec: ptr::null_mut(),
            core: ptr::null_mut(),
            periph_slot: ptr::null_mut(),
            patch_site: ptr::null_mut(),
            native_irq: 0,
            eun: [[0u8; 2048]; 4],
        };
        for (sc, table) in ctx.eun.iter_mut().enumerate() {
            for (i, slot) in table.iter_mut().enumerate() {
                if sc == 3 {
                    *slot = 0;
                    continue;
                }
                let i = i as u32;
                let b55_47 = i >> 2;
                let b55_48 = i >> 3;
                let b55_46 = i >> 1;
                let b48 = (i >> 3) & 1;
                let b47 = (i >> 2) & 1;
                let b46 = (i >> 1) & 1;
                let b45 = i & 1;
                let mut f = 0u8;
                if sc == 0 {
                    if b55_47 != 0 && b55_47 != 0x1FF {
                        f |= F_E;
                    }
                    if b47 == b46 {
                        f |= F_U;
                    }
                } else if sc == 1 {
                    if b55_48 != 0 && b55_48 != 0xFF {
                        f |= F_E;
                    }
                    if b48 == b47 {
                        f |= F_U;
                    }
                } else {
                    if b55_46 != 0 && b55_46 != 0x3FF {
                        f |= F_E;
                    }
                    if b46 == b45 {
                        f |= F_U;
                    }
                }
                if (i & 0x400) != 0 {
                    f |= F_N;
                }
                *slot = f;
            }
        }
        ctx
    }

    /// # Safety
    /// `periph_slot` must point to a live `*mut dyn DspPeriph` for the returned lifetime `'a`.
    #[inline]
    pub(super) unsafe fn periph_from_slot<'a>(periph_slot: *mut ()) -> &'a mut dyn DspPeriph {
        // SAFETY: Caller guarantees `periph_slot` points to a valid live fat pointer.
        unsafe {
            let fat_ptr = *(periph_slot.cast::<*mut dyn DspPeriph>());
            &mut *fat_ptr
        }
    }
}

// ---- Template / Opcode Classification ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]

pub(super) enum TKind {
    None,
    JmpImm,
    JccImm,
    BraImm,
    BraLong,
    BccImm,
    BccLong,
    JsrImm,
    BsrImm,
    BsrLong,
    Rts,
    JclrReg,
    JsetReg,
    JclrPp,
    JsetPp,
    JclrAa,
    JsetAa,
    JclrQq,
    JsetQq,
    JclrEa,
    JsetEa,
    BrclrReg,
    BrsetReg,
    BrclrPp,
    BrsetPp,
    BrclrAa,
    BrsetAa,
    BrclrQq,
    BrsetQq,
    BrclrEa,
    BrsetEa,
    MoveXImm,
    MoveYImm,
    MoveXLong,
    RepImm,
    Nop,
    Do,
    Dor,
    AddI,
    AddL,
    SubI,
    SubL,
    CmpI,
    CmpL,
    AndI,
    AndL,
    OrL,
    Andi,
    Ori,
    DoImm,
    DorImm,
    LuaRel,
    Lua,
    AslI,
    AsrI,
    MovepEa,
    MovepQq,
    MovepReg,
    JsrEa,
    JmpEa,
}

const K_TEMPLATES: &[(&str, TKind)] = &[
    ("000011000000aaaaaaaaaaaa", TKind::JmpImm),
    ("00001110CCCCaaaaaaaaaaaa", TKind::JccImm),
    ("00000101000011aaaa0aaaaa", TKind::BraImm),
    ("000011010001000011000000", TKind::BraLong),
    ("00000101CCCC01aaaa0aaaaa", TKind::BccImm),
    ("00001101000100000100CCCC", TKind::BccLong),
    ("000011010000aaaaaaaaaaaa", TKind::JsrImm),
    ("00000101000010aaaa0aaaaa", TKind::BsrImm),
    ("000011010001000010000000", TKind::BsrLong),
    ("000000000000000000001100", TKind::Rts),
    ("0000101011DDDDDD000bbbbb", TKind::JclrReg),
    ("0000101011DDDDDD001bbbbb", TKind::JsetReg),
    ("0000101010pppppp1S0bbbbb", TKind::JclrPp),
    ("0000101010pppppp1S1bbbbb", TKind::JsetPp),
    ("0000101000aaaaaa1S0bbbbb", TKind::JclrAa),
    ("0000101000aaaaaa1S1bbbbb", TKind::JsetAa),
    ("0000000110qqqqqq1S0bbbbb", TKind::JclrQq),
    ("0000000110qqqqqq1S1bbbbb", TKind::JsetQq),
    ("0000101001MMMRRR1S0bbbbb", TKind::JclrEa),
    ("0000101001MMMRRR1S1bbbbb", TKind::JsetEa),
    ("0000110011DDDDDD100bbbbb", TKind::BrclrReg),
    ("0000110011DDDDDD101bbbbb", TKind::BrsetReg),
    ("0000110011pppppp0S0bbbbb", TKind::BrclrPp),
    ("0000110011pppppp0S1bbbbb", TKind::BrsetPp),
    ("0000110010aaaaaa1S0bbbbb", TKind::BrclrAa),
    ("0000110010aaaaaa1S1bbbbb", TKind::BrsetAa),
    ("0000010010qqqqqq0S0bbbbb", TKind::BrclrQq),
    ("0000010010qqqqqq0S1bbbbb", TKind::BrsetQq),
    ("0000110010MMMRRR0S0bbbbb", TKind::BrclrEa),
    ("0000110010MMMRRR0S1bbbbb", TKind::BrsetEa),
    ("0000001aaaaaaRRR1a0WDDDD", TKind::MoveXImm),
    ("0000001aaaaaaRRR1a1WDDDD", TKind::MoveYImm),
    ("0000101001110RRR1WDDDDDD", TKind::MoveXLong),
    ("00000110iiiiiiii1010hhhh", TKind::RepImm),
    ("000000000000000000000000", TKind::Nop),
    ("0000011001MMMRRR0S000000", TKind::Do),
    ("0000011000aaaaaa0S000000", TKind::Do),
    ("00000110iiiiiiii1000hhhh", TKind::DoImm),
    ("0000011011DDDDDD00000000", TKind::Do),
    ("00000110iiiiiiii1001hhhh", TKind::DorImm),
    ("0000011011DDDDDD00010000", TKind::Dor),
    ("0000000101iiiiii1000d000", TKind::AddI),
    ("00000001010000001100d000", TKind::AddL),
    ("0000000101iiiiii1000d100", TKind::SubI),
    ("00000001010000001100d100", TKind::SubL),
    ("0000000101iiiiii1000d101", TKind::CmpI),
    ("00000001010000001100d101", TKind::CmpL),
    ("0000000101iiiiii1000d110", TKind::AndI),
    ("00000001010000001100d110", TKind::AndL),
    ("00000001010000001100d010", TKind::OrL),
    ("00000000iiiiiiii101110EE", TKind::Andi),
    ("0000010000aaaRRRaaaadddd", TKind::LuaRel),
    ("0000110000011101SiiiiiiD", TKind::AslI),
    ("0000100sW1MMMRRR1Spppppp", TKind::MovepEa),
    ("0000101111MMMRRR10000000", TKind::JsrEa),
    ("0000101011MMMRRR10000000", TKind::JmpEa),
    ("00000111W1MMMRRR0Sqqqqqq", TKind::MovepQq),
    ("0000100sW1dddddd00pppppp", TKind::MovepReg),
    ("0000110000011100SiiiiiiD", TKind::AsrI),
    ("00000100010MMRRR000ddddd", TKind::Lua),
    ("00000000iiiiiiii111110EE", TKind::Ori),
];

pub(super) fn tkinds() -> &'static [TKind] {
    static TABLE: OnceLock<Vec<TKind>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let n = emu::opcode_count();
        let mut v = vec![TKind::None; n];
        for (i, slot) in v.iter_mut().enumerate() {
            if let Some(t) = emu::opcode_template(i) {
                for &(tmpl, kind) in K_TEMPLATES {
                    if t == tmpl {
                        *slot = kind;
                    }
                }
            }
        }
        v
    })
}

pub(super) fn tkind_of(w: u32) -> TKind {
    let idx = emu::lookup_opcode(w);
    if idx == OPCACHE_UNDEFINED { TKind::None } else { tkinds()[idx as usize] }
}

#[inline]
pub(super) fn pword(core: &DspCore, addr: u32) -> u32 {
    if (addr as usize) < DSP_PRAM_SIZE { core.pram[addr as usize] } else { 0 }
}

/// CCR bits written by a parallel ALU opcode (`0xFF` = fallback to interpreter).
pub(super) const fn alu_writes(op: u32) -> u8 {
    if op >= 0x80 {
        return F_E | F_U | F_N | F_Z | F_V;
    }
    if op >= 0x40 {
        return match op & 7 {
            0 | 4 | 5 => F_E | F_U | F_N | F_Z | F_V | F_C,
            1 => 0,
            2 | 3 | 6 => F_N | F_Z | F_V,
            _ => 0xFF,
        };
    }
    match op {
        0x00 | 0x01 | 0x09 => 0,
        0x03 | 0x0B | 0x11 | 0x19 | 0x13 | 0x1B | 0x26 | 0x2E | 0x36 | 0x3E => {
            F_E | F_U | F_N | F_Z | F_V
        }
        0x05 | 0x0D | 0x10 | 0x18 | 0x14 | 0x1C | 0x20 | 0x28 | 0x30 | 0x38 | 0x24 | 0x2C
        | 0x34 | 0x3C | 0x22 | 0x2A | 0x32 | 0x3A => F_E | F_U | F_N | F_Z | F_V | F_C,
        _ => 0xFF,
    }
}

pub(super) fn pm_pure(w: u32, w2: u32) -> bool {
    if (w & 0xFF00_0000) != 0 {
        return false;
    }
    if (w & 0x00FF_E000) == 0x0020_2000 {
        return false;
    }
    let t = (w >> 20) & 0xF;
    let mut mode: i32 = -1;
    let mut xspace = false;
    if t == 0 {
        mode = ((w >> 11) & 7) as i32;
        xspace = ((w >> 15) & 1) == 0;
    } else if t == 1 {
        mode = ((w >> 11) & 7) as i32;
        xspace = ((w >> 14) & 1) == 0;
    } else if t == 4 && (w & 0x00F4_0000) == 0x0040_0000 {
        if (w & (1 << 14)) != 0 {
            mode = ((w >> 11) & 7) as i32;
            xspace = true;
        }
    } else if (4..=7).contains(&t) && (w & (1 << 14)) != 0 {
        mode = ((w >> 11) & 7) as i32;
        xspace = ((w >> 19) & 1) == 0;
    }
    let writes = t == 0 || ((w >> 15) & 1) == 0;
    !(mode == 6 && xspace && is_periph_x(w2 & 0x00FF_FFFF) && writes)
}

pub(super) const fn pm_len(w: u32) -> u32 {
    let t = (w >> 20) & 0xF;
    let has_ea = t == 0 || t == 1 || (t >= 4 && t <= 7 && (w & (1 << 14)) != 0);
    if has_ea && ((w >> 11) & 7) == 6 { 2 } else { 1 }
}

pub(super) const fn cc_reads(cc: u32) -> u8 {
    match cc & 7 {
        0 => F_C,
        1 => F_N | F_V,
        2 => F_Z,
        3 => F_N,
        4 => F_Z | F_U | F_E,
        5 => F_E,
        6 => 0,
        _ => F_Z | F_N | F_V,
    }
}

pub(super) const fn cc_has_host(cc: u32) -> bool {
    matches!(cc, 0 | 8 | 1 | 9 | 2 | 10 | 3 | 11 | 7 | 15)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Fallback,
    Fb2,
    Nop,
    Pm,
    Rep,
    MoveXyImm,
    MoveXLong,
    AluImm,
    LogicSr,
    DoImm,
    LuaRel,
    Lua,
    ShiftImm,
    Movep,
    Jmp,
    Jcc,
    Jsr,
    Rts,
    BitBr,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Ins {
    pub(super) kind: Kind,
    pub(super) pc: u32,
    pub(super) w: u32,
    pub(super) w2: u32,
    pub(super) len: u32,
    pub(super) term: bool,
    pub(super) target: u32,
    pub(super) cc: u32,
    pub(super) space: u32,
    pub(super) bset: bool,
    pub(super) bmode: u8,
    pub(super) bbit: u8,
    pub(super) breg: usize,
    pub(super) bspace: u32,
    pub(super) baddr: u32,
    pub(super) preg: i32,
    pub(super) iw: u32,
    pub(super) iw2: u32,
    pub(super) count: u32,
    pub(super) ix: u32,
    pub(super) id: usize,
    pub(super) iop: u8,
    pub(super) isext: bool,
    pub(super) fr: u8,
    pub(super) fw: u8,
    pub(super) live: u8,
    pub(super) fuse: u8,
    pub(super) fd: usize,
}

impl Default for Ins {
    fn default() -> Self {
        Self {
            kind: Kind::Fallback,
            pc: 0,
            w: 0,
            w2: 0,
            len: 1,
            term: false,
            target: 0,
            cc: 0,
            space: 0,
            bset: false,
            bmode: 0,
            bbit: 0,
            breg: 0,
            bspace: 0,
            baddr: 0,
            preg: -1,
            iw: 0,
            iw2: 0,
            count: 0,
            ix: 0,
            id: 0,
            iop: 0,
            isext: false,
            fr: F_ALL,
            fw: 0,
            live: F_ALL,
            fuse: 0,
            fd: 0,
        }
    }
}

pub(super) const fn lazy_alu(op: u32) -> bool {
    let aw = alu_writes(op);
    if aw == 0xFF || aw == 0 {
        return false;
    }
    if op >= 0x80 {
        return true;
    }
    if op >= 0x40 {
        let k = op & 7;
        return k == 0 || k == 4 || k == 5;
    }
    op != 0x13 && op != 0x1B
}

#[cfg(target_arch = "x86_64")]
pub(super) fn lazy_capable(ins: &Ins) -> bool {
    match ins.kind {
        Kind::Pm => lazy_alu(ins.w & 0xFF),
        Kind::Rep => lazy_alu(ins.iw & 0xFF),
        Kind::AluImm => ins.iop <= 2,
        Kind::ShiftImm => true,
        _ => false,
    }
}

pub(super) fn pm_alu_only(ins: &Ins) -> bool {
    ins.kind == Kind::Pm && (ins.w & 0x00FF_FF00) == 0x0020_0000
}

pub(super) const fn pm_is_cmp(op: u32) -> bool {
    op == 0x05 || op == 0x0D || (op >= 0x40 && op < 0x80 && (op & 7) == 5)
}

pub(super) fn fuse_of(prev: &Ins, cc: u32) -> (u8, usize) {
    if !cc_has_host(cc) {
        return (0, 0);
    }
    if pm_alu_only(prev) && pm_is_cmp(prev.w & 0xFF) {
        return (1, (((prev.w & 0xFF) >> 3) & 1) as usize);
    }
    if prev.kind == Kind::AluImm && prev.iop == 2 {
        return (1, prev.id);
    }
    if !matches!(cc, 2 | 10 | 3 | 11) {
        return (0, 0);
    }
    if pm_alu_only(prev) && lazy_alu(prev.w & 0xFF) && !pm_is_cmp(prev.w & 0xFF) {
        return (2, (((prev.w & 0xFF) >> 3) & 1) as usize);
    }
    if prev.kind == Kind::AluImm && prev.iop <= 1 {
        return (2, prev.id);
    }
    (0, 0)
}

pub(super) fn decode(core: &DspCore, pc: u32, la_cand: &[u8; 0x10000], step_mode: bool) -> Ins {
    let mut ins = decode_raw(core, pc, la_cand, step_mode);
    if ins.kind == Kind::Jcc {
        ins.fr = cc_reads(ins.cc);
    }
    ins
}

fn decode_raw(core: &DspCore, pc: u32, la_cand: &[u8; 0x10000], step_mode: bool) -> Ins {
    let mut ins = Ins { pc, w: pword(core, pc), w2: pword(core, pc + 1), ..Ins::default() };
    let w = ins.w;
    if (pc as usize) >= DSP_PRAM_SIZE || (w & 0xFF00_0000) != 0 {
        ins.kind = Kind::Fallback;
        ins.term = true;
        return ins;
    }
    if w >= 0x10_0000 {
        ins.len = pm_len(w);
        if ((pc + ins.len) as usize) > DSP_PRAM_SIZE || !pm_pure(w, ins.w2) {
            ins.len = 1;
            ins.term = true;
            return ins;
        }
        let aw = alu_writes(w & 0xFF);
        ins.kind = Kind::Pm;
        if aw == 0xFF {
            ins.fr = F_ALL;
            ins.fw = 0;
        } else {
            ins.fr = 0;
            ins.fw = aw;
        }
        return ins;
    }

    let t = tkind_of(w);
    let fallback = |mut i: Ins| -> Ins {
        i.kind = Kind::Fallback;
        i.len = 1;
        i.term = true;
        i.fr = F_ALL;
        i.fw = 0;
        i
    };

    match t {
        TKind::Nop => {
            ins.kind = Kind::Nop;
            ins.fr = 0;
            ins
        }
        TKind::JmpImm => {
            ins.kind = Kind::Jmp;
            ins.target = w & 0xFFF;
            ins.term = true;
            ins
        }
        TKind::JccImm => {
            ins.kind = Kind::Jcc;
            ins.target = w & 0xFFF;
            ins.cc = (w >> 12) & 0xF;
            ins.term = true;
            ins
        }
        TKind::BraImm | TKind::BccImm | TKind::BsrImm => {
            let xxx = (w & 0x1F) + ((w & (0xF << 6)) >> 1);
            ins.target = pc.wrapping_add(sext(9, xxx) as u32) & 0x00FF_FFFF;
            ins.kind = match t {
                TKind::BsrImm => Kind::Jsr,
                TKind::BccImm => Kind::Jcc,
                _ => Kind::Jmp,
            };
            if t == TKind::BccImm {
                ins.cc = (w >> 12) & 0xF;
            }
            ins.term = true;
            ins
        }
        TKind::BraLong | TKind::BccLong | TKind::BsrLong => {
            if ((pc + 1) as usize) >= DSP_PRAM_SIZE {
                return fallback(ins);
            }
            ins.len = 2;
            ins.target = pc.wrapping_add(ins.w2) & 0x00FF_FFFF;
            ins.kind = match t {
                TKind::BsrLong => Kind::Jsr,
                TKind::BccLong => Kind::Jcc,
                _ => Kind::Jmp,
            };
            if t == TKind::BccLong {
                ins.cc = w & 0xF;
            }
            ins.term = true;
            ins
        }
        TKind::JsrImm => {
            ins.kind = Kind::Jsr;
            ins.target = w & 0xFFF;
            ins.term = true;
            ins
        }
        TKind::Rts => {
            ins.kind = Kind::Rts;
            ins.term = true;
            ins
        }
        TKind::JclrReg
        | TKind::JsetReg
        | TKind::BrclrReg
        | TKind::BrsetReg
        | TKind::JclrPp
        | TKind::JsetPp
        | TKind::BrclrPp
        | TKind::BrsetPp
        | TKind::JclrAa
        | TKind::JsetAa
        | TKind::BrclrAa
        | TKind::BrsetAa
        | TKind::JclrQq
        | TKind::JsetQq
        | TKind::BrclrQq
        | TKind::BrsetQq
        | TKind::JclrEa
        | TKind::JsetEa
        | TKind::BrclrEa
        | TKind::BrsetEa => {
            if ((pc + 1) as usize) >= DSP_PRAM_SIZE {
                return fallback(ins);
            }
            ins.kind = Kind::BitBr;
            ins.len = 2;
            ins.bset = matches!(
                t,
                TKind::JsetReg
                    | TKind::BrsetReg
                    | TKind::JsetPp
                    | TKind::BrsetPp
                    | TKind::JsetAa
                    | TKind::BrsetAa
                    | TKind::JsetQq
                    | TKind::BrsetQq
                    | TKind::JsetEa
                    | TKind::BrsetEa
            );
            let rel = matches!(
                t,
                TKind::BrclrReg
                    | TKind::BrsetReg
                    | TKind::BrclrPp
                    | TKind::BrsetPp
                    | TKind::BrclrAa
                    | TKind::BrsetAa
                    | TKind::BrclrQq
                    | TKind::BrsetQq
                    | TKind::BrclrEa
                    | TKind::BrsetEa
            );
            ins.bbit = (w & 0x1F) as u8;
            ins.target = if rel { pc.wrapping_add(ins.w2) & 0x00FF_FFFF } else { ins.w2 };
            match t {
                TKind::JclrPp | TKind::JsetPp | TKind::BrclrPp | TKind::BrsetPp => {
                    ins.bmode = 1;
                    ins.bspace = (w >> 6) & 1;
                    ins.baddr = 0x00FF_FFC0 + ((w >> 8) & 0x3F);
                }
                TKind::JclrQq | TKind::JsetQq | TKind::BrclrQq | TKind::BrsetQq => {
                    ins.bmode = 1;
                    ins.bspace = (w >> 6) & 1;
                    ins.baddr = 0x00FF_FF80 + ((w >> 8) & 0x3F);
                }
                TKind::JclrAa | TKind::JsetAa | TKind::BrclrAa | TKind::BrsetAa => {
                    ins.bmode = 1;
                    ins.bspace = (w >> 6) & 1;
                    ins.baddr = (w >> 8) & 0x3F;
                }
                TKind::JclrEa | TKind::JsetEa | TKind::BrclrEa | TKind::BrsetEa => {
                    ins.bmode = 2;
                    ins.bspace = (w >> 6) & 1;
                }
                _ => {
                    ins.bmode = 0;
                    ins.breg = ((w >> 8) & 0x3F) as usize;
                    if matches!(
                        ins.breg,
                        DSP_REG_A0 | DSP_REG_A1 | DSP_REG_A2 | DSP_REG_B0 | DSP_REG_B1 | DSP_REG_B2
                    ) {
                        return fallback(ins);
                    }
                }
            }
            ins.fr = 0;
            ins.term = true;
            ins
        }
        TKind::MoveXImm | TKind::MoveYImm => {
            ins.kind = Kind::MoveXyImm;
            ins.space = if t == TKind::MoveYImm { DSP_SPACE_Y } else { DSP_SPACE_X };
            let read_to_reg = ((w >> 4) & 1) != 0;
            ins.fr = if !read_to_reg && ins.space == DSP_SPACE_X { F_ALL } else { 0 };
            ins
        }
        TKind::MoveXLong => {
            if ((pc + 1) as usize) >= DSP_PRAM_SIZE {
                return fallback(ins);
            }
            let numreg = w & 0x3F;
            let read_to_reg = ((w >> 6) & 1) != 0;
            if numreg >= 0x28 {
                return fallback(ins);
            }
            ins.kind = Kind::MoveXLong;
            ins.len = 2;
            ins.fr = if !read_to_reg { F_ALL } else { 0 };
            ins
        }
        TKind::AddI
        | TKind::AddL
        | TKind::SubI
        | TKind::SubL
        | TKind::CmpI
        | TKind::CmpL
        | TKind::AndI
        | TKind::AndL
        | TKind::OrL => {
            let lng =
                matches!(t, TKind::AddL | TKind::SubL | TKind::CmpL | TKind::AndL | TKind::OrL);
            if lng && ((pc + 1) as usize) >= DSP_PRAM_SIZE {
                return fallback(ins);
            }
            ins.kind = Kind::AluImm;
            ins.len = if lng { 2 } else { 1 };
            ins.ix = if lng { ins.w2 & 0x00FF_FFFF } else { (w >> 8) & 0x3F };
            ins.id = ((w >> 3) & 1) as usize;
            ins.iop = match t {
                TKind::AddI | TKind::AddL => 0,
                TKind::SubI | TKind::SubL => 1,
                TKind::CmpI | TKind::CmpL => 2,
                TKind::AndI | TKind::AndL => 3,
                _ => 4,
            };
            ins.isext = ins.iop <= 2;
            ins.fr = 0;
            ins.fw = if ins.iop <= 2 { F_E | F_U | F_N | F_Z | F_V | F_C } else { F_N | F_Z | F_V };
            ins
        }
        TKind::Andi | TKind::Ori => {
            let ee = (w & 3) as usize;
            if ee == 3 || (t == TKind::Ori && ee == 0 && (((w >> 8) & 0xFF) & 0xA0) != 0) {
                return fallback(ins);
            }
            ins.kind = Kind::LogicSr;
            ins.iop = u8::from(t == TKind::Ori);
            ins.id = ee;
            ins.ix = (w >> 8) & 0xFF;
            ins.fr = F_ALL;
            ins.fw = 0;
            if ee == 0 {
                ins.term = true;
            }
            ins
        }
        TKind::JsrEa | TKind::JmpEa => {
            if ((w >> 8) & 0x3F) != 0x30 || ((pc + 1) as usize) >= DSP_PRAM_SIZE {
                return fallback(ins);
            }
            ins.kind = if t == TKind::JsrEa { Kind::Jsr } else { Kind::Jmp };
            ins.len = 2;
            ins.target = ins.w2 & 0x00FF_FFFF;
            ins.term = true;
            ins
        }
        TKind::MovepEa | TKind::MovepQq | TKind::MovepReg => {
            ins.kind = Kind::Movep;
            ins.fr = F_ALL;
            if t == TKind::MovepQq {
                ins.bspace = DSP_SPACE_X;
                ins.baddr = 0x00FF_FF80 + (w & 0x3F);
            } else {
                ins.bspace = (w >> 16) & 1;
                ins.baddr = 0x00FF_FFC0 + (w & 0x3F);
            }
            if t == TKind::MovepReg {
                ins.preg = ((w >> 8) & 0x3F) as i32;
                if ins.preg >= 0x28 {
                    return fallback(ins);
                }
                return ins;
            }
            ins.space = (w >> 6) & 1;
            let mode = (w >> 11) & 7;
            let n = (w >> 8) & 7;
            if mode == 6 {
                if ((pc + 1) as usize) >= DSP_PRAM_SIZE {
                    return fallback(ins);
                }
                ins.len = 2;
                if n == 0 && ins.space == DSP_SPACE_X && is_periph_x(ins.w2 & 0x00FF_FFFF) {
                    return fallback(ins);
                }
            }
            ins
        }
        TKind::LuaRel => {
            ins.kind = Kind::LuaRel;
            ins.fr = F_ALL;
            ins
        }
        TKind::AslI | TKind::AsrI => {
            let n = (w >> 1) & 0x3F;
            if n == 0 || n > 55 {
                return fallback(ins);
            }
            ins.kind = Kind::ShiftImm;
            ins.iop = u8::from(t == TKind::AslI);
            ins.ix = n;
            ins.id = (w & 1) as usize;
            ins.isext = ((w >> 7) & 1) != 0;
            ins.fr = 0;
            ins.fw = F_E | F_U | F_N | F_Z | F_V | F_C;
            ins
        }
        TKind::Lua => {
            if ((w & 0x1F) as usize) < DSP_REG_R0 {
                return fallback(ins);
            }
            ins.kind = Kind::Lua;
            ins.fr = 0;
            ins
        }
        TKind::DoImm | TKind::DorImm => {
            if ((pc + 2) as usize) > DSP_PRAM_SIZE {
                return fallback(ins);
            }
            ins.kind = Kind::DoImm;
            ins.len = 2;
            ins.count = ((w >> 8) & 0xFF) + ((w & 0xF) << 8);
            ins.target =
                if t == TKind::DoImm { ins.w2 & 0xFFFF } else { pc.wrapping_add(ins.w2) & 0xFFFF };
            if ins.count == 0 {
                ins.kind = Kind::Fb2;
                ins.fr = F_ALL;
                return ins;
            }
            ins.fr = F_ALL;
            ins.fw = 0;
            ins
        }
        TKind::Do | TKind::Dor => {
            if ((pc + 2) as usize) > DSP_PRAM_SIZE {
                return fallback(ins);
            }
            ins.kind = Kind::Fb2;
            ins.len = 2;
            ins.fr = F_ALL;
            ins.fw = 0;
            ins
        }
        TKind::RepImm => {
            if ((pc + 1) as usize) >= DSP_PRAM_SIZE || la_cand[pc as usize] != 0 || step_mode {
                return fallback(ins);
            }
            let iw = pword(core, pc + 1);
            if iw < 0x10_0000 || (iw & 0xFF00_0000) != 0 {
                return fallback(ins);
            }
            let ilen = pm_len(iw);
            if ((pc + 1 + ilen) as usize) > DSP_PRAM_SIZE {
                return fallback(ins);
            }
            let iw2 = pword(core, pc + 2);
            if !pm_pure(iw, iw2) {
                return fallback(ins);
            }
            let aw = alu_writes(iw & 0xFF);
            ins.kind = Kind::Rep;
            ins.iw = iw;
            ins.iw2 = iw2;
            ins.len = 1 + ilen;
            let n = ((w >> 8) & 0xFF) + ((w & 0xF) << 8);
            ins.count = if n != 0 { n } else { 0x1_0000 };
            ins.fr = if aw == 0xFF { F_ALL } else { 0 };
            ins.fw = if aw == 0xFF { 0 } else { aw };
            ins
        }
        TKind::None => fallback(ins),
    }
}

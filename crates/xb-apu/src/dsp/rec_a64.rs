//! AArch64 JIT recompiler backend for the Motorola DSP56300 core.
//!
//! Compiles DSP56300 basic blocks and hardware `DO`/`REP` loops into native AArch64 instructions
//! backed by `forge-jit-memory` (`CodeMemory`, dual-mapped W^X on Android/Linux and `MAP_JIT` on
//! macOS with full instruction-cache maintenance).
//!
//! Register convention inside compiled DSP code:
//! - `x19`: `*mut DspCore`
//! - `x20`: 56-bit accumulator `A` left-aligned in bits `63:8` (bits `7:0` are always 0)
//! - `x21`: 56-bit accumulator `B` left-aligned in bits `63:8` (bits `7:0` are always 0)
//! - `x22`: signed cycle budget (`i64`)
//! - `x23`: `*mut Ctx`
//! - `x24`: `&core.xram[0]`
//! - `x25`: `&core.yram[0]`
//! - `x26`: `&core.mixbuffer[0]`
//! - `x27`: `&ctx.eun[0][0]`
//! - `x28`: `REP` loop counter
//! - `w8..w11`: parallel-move value/address temporaries (spilled to `[sp, #0..16]` across calls)
//! - `w4`: CCR flag accumulator during ALU/shift ops

#![expect(unsafe_code, reason = "emits and executes native AArch64 JIT code via CodeMemory")]

use std::ptr;
use std::time::Instant;

use forge_jit_memory::CodeMemory;

use super::a64::{Asm, Cc};
use super::cpu::{DspCore, DspPeriph};
use super::emu;
pub(crate) use super::rec_decode::rec_enabled;
use super::rec_decode::{
    Ctx, EnterFn, F_ALL, F_C, F_E, F_L, F_N, F_U, F_V, F_Z, Ins, Kind, OFF_EUN, OFF_MIX, OFF_PC,
    OFF_SSH, OFF_SSL, OFF_XRAM, OFF_YRAM, SR_GUARD, SR_LF, TKind, alu_writes, compile_cap_ns,
    decode, fuse_of, mode_of, roff, sext, tkind_of, tkinds,
};
pub(crate) use super::rec_test::rec_selftest;
use super::regs::{
    DSP_INTERRUPT_NONE, DSP_MIXBUFFER_ALIAS, DSP_MIXBUFFER_BASE, DSP_MIXBUFFER_SIZE, DSP_PRAM_SIZE,
    DSP_REG_A, DSP_REG_A0, DSP_REG_A1, DSP_REG_A2, DSP_REG_B, DSP_REG_B0, DSP_REG_B1, DSP_REG_B2,
    DSP_REG_LA, DSP_REG_LC, DSP_REG_LCSAVE, DSP_REG_M0, DSP_REG_N0, DSP_REG_OMR, DSP_REG_R0,
    DSP_REG_SP, DSP_REG_SR, DSP_REG_SSH, DSP_REG_SSL, DSP_REG_X0, DSP_REG_X1, DSP_REG_Y0,
    DSP_REG_Y1, DSP_SPACE_X, DSP_SPACE_Y, DSP_YRAM_SIZE, REGISTERS_MASK,
};

pub const HAS_RECOMPILER: bool = true;

const BUF_SIZE: usize = 8 << 20;

// Fixed register assignments.
const CORE: u32 = 19;
const ACC_A: u32 = 20;
const ACC_B: u32 = 21;
const BUDGET: u32 = 22;
const CTX: u32 = 23;
const XRAM: u32 = 24;
const YRAM: u32 = 25;
const MIXBUF: u32 = 26;
const EUN: u32 = 27;
const REP_CNT: u32 = 28;
const SP: u32 = 31;

// Parallel-move scratch registers (spilled to `[sp, #0..16]` across calls).
const R8: u32 = 8;
const R9: u32 = 9;
const R10: u32 = 10;
const R11: u32 = 11;

// Flag accumulator register during ALU / shift evaluation.
const FLG: u32 = 4;

const fn cc_host_a64(cc: u32) -> Option<Cc> {
    match cc {
        0 => Some(Cc::Hs),  // CC (no borrow: C == 1 on AArch64 cmp)
        8 => Some(Cc::Lo),  // CS (borrow: C == 0 on AArch64 cmp)
        1 => Some(Cc::Ge),  // GE
        9 => Some(Cc::Lt),  // LT
        2 => Some(Cc::Ne),  // NE
        10 => Some(Cc::Eq), // EQ
        3 => Some(Cc::Pl),  // PL
        11 => Some(Cc::Mi), // MI
        7 => Some(Cc::Gt),  // GT
        15 => Some(Cc::Le), // LE
        _ => None,
    }
}

pub struct RecInner {
    code: CodeMemory,
    /// Cold entry table (mode 0..8, pc 0..4096): loads `A`/`B` into `x20`/`x21`.
    entry: Box<[[*const u8; DSP_PRAM_SIZE]; 8]>,
    /// Warm entry table (stable heap address baked into JIT `RTS`): expects `A`/`B` in `x20`/`x21`.
    warm: Box<[[*const u8; DSP_PRAM_SIZE]; 8]>,
    /// `LA` candidate table (stable heap address baked into JIT `loop_end`).
    la_cand: Box<[u8; 0x10000]>,
    /// Unique loop start PC per `LA` (`0` if none or ambiguous).
    la_start: Box<[u32; 0x10000]>,
    gen_id: u32,
    ctx: Ctx,
    enter: Option<EnterFn>,
    exit_code: usize,
    broken: bool,
    max_block: usize,
    step_mode: bool,
    exact_budget: bool,
    run_compile_ns: u64,
    fl_seen: Vec<u8>,
    fl_steps: u32,
    asm_scratch: Asm,
}

// ---- Extern "C" Runtime Helpers Called by AArch64 JIT Code ----

unsafe extern "C" fn h_read_x(ctx: *mut Ctx, addr: u32) -> u32 {
    // SAFETY: `ctx`, `core`, and `periph_slot` are valid for the duration of `RecInner::run`.
    unsafe {
        let core = &mut *(*ctx).core;
        let periph = Ctx::periph_from_slot((*ctx).periph_slot);
        core.read_memory(DSP_SPACE_X, addr & 0x00FF_FFFF, periph)
    }
}

unsafe extern "C" fn h_read_y(core: *mut DspCore, addr: u32) -> u32 {
    // SAFETY: `core` is valid for the duration of `RecInner::run`.
    unsafe { (*core).read_memory_direct(DSP_SPACE_Y, addr & 0x00FF_FFFF) }
}

unsafe extern "C" fn h_write_x(ctx: *mut Ctx, addr: u32, val: u32) -> u32 {
    // SAFETY: `ctx`, `rec`, `core`, and `periph_slot` are valid during `RecInner::run`.
    unsafe {
        let core = &mut *(*ctx).core;
        let periph = Ctx::periph_from_slot((*ctx).periph_slot);
        core.write_memory(DSP_SPACE_X, addr & 0x00FF_FFFF, val, periph);
        let rec = &*((*ctx).rec.cast::<RecInner>());
        u32::from(core.is_idle || core.pram_gen != rec.gen_id || periph.dma_running())
    }
}

unsafe extern "C" fn h_write_y(core: *mut DspCore, addr: u32, val: u32) {
    // SAFETY: `core` is valid for the duration of `RecInner::run`.
    unsafe {
        (*core).write_memory_direct(DSP_SPACE_Y, addr & 0x00FF_FFFF, val);
    }
}

unsafe extern "C" fn h_ea_rnn(core: *mut DspCore, n: u32) -> u32 {
    // SAFETY: `core` is valid for the duration of `RecInner::run`.
    unsafe {
        let c = &mut *core;
        let idx = (n & 7) as usize;
        let cur = c.registers[DSP_REG_R0 + idx];
        emu::update_rn(c, idx, c.registers[DSP_REG_N0 + idx] as i16);
        let a = c.registers[DSP_REG_R0 + idx];
        c.registers[DSP_REG_R0 + idx] = cur;
        a
    }
}

unsafe extern "C" fn h_update_rn(core: *mut DspCore, numreg: u32, modifier: i32) {
    // SAFETY: `core` is valid for the duration of `RecInner::run`.
    unsafe {
        emu::update_rn(&mut *core, (numreg & 7) as usize, modifier as i16);
    }
}

unsafe extern "C" fn h_alu(core: *mut DspCore, op: u32, sm: u32) {
    // SAFETY: `core` is valid for the duration of `RecInner::run`.
    unsafe {
        let c = &mut *core;
        emu::execute_alu_op(c, op as u8);
        if sm != 0 {
            emu::alu_sm(c, op as u8);
        }
    }
}

unsafe extern "C" fn h_fallback(ctx: *mut Ctx, pc: u32) {
    // SAFETY: `ctx`, `core`, and `periph_slot` are valid during `RecInner::run`.
    unsafe {
        let core = &mut *(*ctx).core;
        let periph = Ctx::periph_from_slot((*ctx).periph_slot);
        core.pc = pc;
        core.execute_instruction(periph);
    }
}

unsafe extern "C" fn h_fallback2(ctx: *mut Ctx, pc: u32, next: u32) -> u32 {
    // SAFETY: `ctx`, `rec`, `core`, and `periph_slot` are valid during `RecInner::run`.
    unsafe {
        let core = &mut *(*ctx).core;
        let periph = Ctx::periph_from_slot((*ctx).periph_slot);
        core.pc = pc;
        core.execute_instruction(periph);
        let rec = &*((*ctx).rec.cast::<RecInner>());
        u32::from(core.pc == next && !core.is_idle && rec.clean(core, periph))
    }
}

unsafe extern "C" fn h_push(ctx: *mut Ctx, ret: u32) -> u32 {
    // SAFETY: `ctx` and `core` are valid during `RecInner::run`.
    unsafe {
        let x = &mut *ctx;
        let core = &mut *x.core;
        let sr = core.registers[DSP_REG_SR];
        core.stack_push(ret, sr, false);
        if core.interrupt_counter != 0 {
            x.native_irq = 1;
            return 0;
        }
        1
    }
}

unsafe extern "C" fn h_rts(ctx: *mut Ctx) {
    // SAFETY: `ctx` and `core` are valid during `RecInner::run`.
    unsafe {
        let x = &mut *ctx;
        let core = &mut *x.core;
        let (new_pc, _new_sr) = core.stack_pop();
        core.pc = new_pc;
        core.loop_check();
        if core.interrupt_counter != 0 {
            x.native_irq = 1;
        }
    }
}

unsafe extern "C" fn h_loop_check(ctx: *mut Ctx) {
    // SAFETY: `ctx` and `core` are valid during `RecInner::run`.
    unsafe {
        let x = &mut *ctx;
        let core = &mut *x.core;
        core.loop_check();
        if core.interrupt_counter != 0 {
            x.native_irq = 1;
        }
    }
}

unsafe extern "C" fn h_loop_end(ctx: *mut Ctx, mode: i32) -> u32 {
    // SAFETY: `ctx`, `rec`, `core`, and `periph_slot` are valid during `RecInner::run`.
    unsafe {
        let core = &mut *(*ctx).core;
        let periph = Ctx::periph_from_slot((*ctx).periph_slot);
        core.loop_end();
        if core.interrupt_counter != 0 {
            (*ctx).native_irq = 1;
            return 0;
        }
        let rec = &*((*ctx).rec.cast::<RecInner>());
        u32::from(rec.clean(core, periph) && mode_of(core) == (mode as usize))
    }
}

unsafe fn lookup_code(ctx: *mut Ctx) -> *const u8 {
    // SAFETY: `ctx`, `rec`, `core`, and `periph_slot` are valid during `RecInner::run`.
    unsafe {
        let core = &*(*ctx).core;
        let periph = Ctx::periph_from_slot((*ctx).periph_slot);
        let rec = &mut *((*ctx).rec.cast::<RecInner>());
        if core.is_idle || (core.pc as usize) >= DSP_PRAM_SIZE || !rec.clean(core, periph) {
            return ptr::null();
        }
        let sc = mode_of(core);
        let mut e = rec.entry[sc][core.pc as usize];
        if e.is_null() && rec.code.capacity() - rec.code.used() >= 256 * 1024 {
            e = rec.compile(core, core.pc, sc);
        }
        e
    }
}

unsafe extern "C" fn h_lookup(ctx: *mut Ctx) -> *const u8 {
    // SAFETY: Forwarded from JIT while `RecInner::run` is active.
    unsafe { lookup_code(ctx) }
}

unsafe extern "C" fn h_link(ctx: *mut Ctx, site: *const u8) -> *const u8 {
    // SAFETY: `ctx` is valid during `RecInner::run`; `site` is a 4-byte-aligned `b` instruction
    // inside `rec.code`, which is exclusively owned by this thread and not running at `site`.
    unsafe {
        let e = lookup_code(ctx);
        if !e.is_null() && !site.is_null() {
            let x = &*ctx;
            let core = &*x.core;
            let rec = &mut *(x.rec.cast::<RecInner>());
            let w = rec.warm[mode_of(core)][core.pc as usize];
            if !w.is_null() {
                let word = Asm::b_far_word(site as usize, w as usize);
                let _ = rec.code.patch_words(site, &[word]);
            }
        }
        e
    }
}

unsafe extern "C" fn h_do(ctx: *mut Ctx, la: u32, lc: u32, ret: u32) -> u32 {
    // SAFETY: `ctx` and `core` are valid during `RecInner::run`.
    unsafe {
        let x = &mut *ctx;
        let core = &mut *x.core;
        let old_la = core.registers[DSP_REG_LA];
        let old_lc = core.registers[DSP_REG_LC];
        core.stack_push(old_la, old_lc, false);
        core.registers[DSP_REG_LA] = la;
        let sr = core.registers[DSP_REG_SR];
        core.stack_push(ret, sr, false);
        core.registers[DSP_REG_SR] |= SR_LF;
        core.registers[DSP_REG_LC] = lc;
        if core.interrupt_counter != 0 {
            x.native_irq = 1;
            return 0;
        }
        1
    }
}

unsafe extern "C" fn h_next(ctx: *mut Ctx, next: u32) -> *const u8 {
    // SAFETY: `ctx` and `core` are valid during `RecInner::run`.
    unsafe {
        let x = &mut *ctx;
        let core = &mut *x.core;
        core.pc = next;
        core.loop_check();
        if core.interrupt_counter != 0 {
            x.native_irq = 1;
        }
        lookup_code(ctx)
    }
}

// ---- AArch64 Code Generator ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LabelId(usize);

#[derive(Default)]
struct Label {
    pos: Option<usize>,
    fix: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AccState {
    None,
    Clean,
    Dirty,
}

enum Deferred {
    ExitStub {
        lbl: LabelId,
        acc: [AccState; 2],
        k_done: i32,
        pc: Option<u32>,
        dyn_exit: bool,
    },
    SetL {
        stub: LabelId,
        back: LabelId,
    },
    UpdateRn {
        slow: LabelId,
        done: LabelId,
        n: usize,
        kind: u8,
    },
    EaRnn {
        slow: LabelId,
        done: LabelId,
        n: usize,
        dst: u32,
    },
    RdSlow {
        slow: LabelId,
        done: LabelId,
        space: u32,
        addr: u32,
        dst: u32,
    },
    WrSlow {
        slow: LabelId,
        done: LabelId,
        space: u32,
        addr: u32,
        val: u32,
        exit_after: Option<LabelId>,
    },
    SBit {
        slow: LabelId,
        back: LabelId,
        acc_reg: u32,
        bit: u32,
    },
    Accu24Sat {
        sat: LabelId,
        done: LabelId,
        acc_reg: u32,
        dst: u32,
        ly: Option<u32>,
    },
    SmSat {
        slow: LabelId,
        back: LabelId,
        acc_reg: u32,
        rounded: bool,
        w: u8,
    },
    DoImmSlow {
        slow: LabelId,
        on: LabelId,
        bad: LabelId,
        la: u32,
        lc: u32,
        next: u32,
    },
    JsrSlow {
        slow: LabelId,
        on: LabelId,
        acc: [AccState; 2],
        next: u32,
        target: u32,
    },
    RtsSlow {
        slow: LabelId,
        miss: LabelId,
        acc: [AccState; 2],
    },
    AfterExit {
        ex: LabelId,
        acc: [AccState; 2],
        k_done: i32,
        next: u32,
    },
}

struct Gen<'a> {
    asm: &'a mut Asm,
    warm_table: &'a [[*const u8; DSP_PRAM_SIZE]; 8],
    la_cand: &'a [u8; 0x10000],
    la_start: &'a [u32; 0x10000],
    exit_code: usize,
    pc0: u32,
    scale: usize,
    mode: usize,
    sm: bool,
    acc: [AccState; 2],
    labels: Vec<Label>,
    deferred: Vec<Deferred>,
    loop_head: LabelId,
    inner_ok: bool,
    inner_head: LabelId,
    inner_end: LabelId,
    head_stub: LabelId,
    n_ins: i32,
    k: i32,
}

impl<'a> Gen<'a> {
    fn new(
        asm: &'a mut Asm,
        warm_table: &'a [[*const u8; DSP_PRAM_SIZE]; 8],
        la_cand: &'a [u8; 0x10000],
        la_start: &'a [u32; 0x10000],
        exit_code: usize,
        pc0: u32,
        mode: usize,
    ) -> Self {
        let mut labels = Vec::with_capacity(64);
        labels.push(Label::default()); // 0: loop_head
        labels.push(Label::default()); // 1: inner_head
        labels.push(Label::default()); // 2: inner_end
        labels.push(Label::default()); // 3: head_stub
        Self {
            asm,
            warm_table,
            la_cand,
            la_start,
            exit_code,
            pc0,
            scale: mode & 3,
            mode,
            sm: (mode & 4) != 0,
            acc: [AccState::None, AccState::None],
            labels,
            deferred: Vec::with_capacity(32),
            loop_head: LabelId(0),
            inner_ok: false,
            inner_head: LabelId(1),
            inner_end: LabelId(2),
            head_stub: LabelId(3),
            n_ins: 0,
            k: 0,
        }
    }

    #[inline]
    const fn accr(i: usize) -> u32 {
        if i != 0 { ACC_B } else { ACC_A }
    }

    #[inline]
    const fn ro(idx: usize) -> u32 {
        roff(idx) as u32
    }

    fn new_label(&mut self) -> LabelId {
        let id = LabelId(self.labels.len());
        self.labels.push(Label::default());
        id
    }

    fn bind(&mut self, id: LabelId) {
        let pos = self.asm.pos();
        self.labels[id.0].pos = Some(pos);
        let fixes = std::mem::take(&mut self.labels[id.0].fix);
        for at in fixes {
            self.asm.patch(at, pos);
        }
    }

    fn br_to(&mut self, at: usize, id: LabelId) {
        if let Some(pos) = self.labels[id.0].pos {
            self.asm.patch(at, pos);
        } else {
            self.labels[id.0].fix.push(at);
        }
    }

    fn b(&mut self, id: LabelId) {
        let at = self.asm.b();
        self.br_to(at, id);
    }

    fn b_cond(&mut self, cc: Cc, id: LabelId) {
        let at = self.asm.b_cond(cc);
        self.br_to(at, id);
    }

    fn cbz_w(&mut self, r: u32, id: LabelId) {
        let at = self.asm.cbz_w(r);
        self.br_to(at, id);
    }

    fn cbnz_w(&mut self, r: u32, id: LabelId) {
        let at = self.asm.cbnz_w(r);
        self.br_to(at, id);
    }

    fn tbz_x(&mut self, r: u32, bit: u32, id: LabelId) {
        let at = self.asm.tbz_x(r, bit);
        self.br_to(at, id);
    }

    fn tbnz_x(&mut self, r: u32, bit: u32, id: LabelId) {
        let at = self.asm.tbnz_x(r, bit);
        self.br_to(at, id);
    }

    fn call_fn(&mut self, addr: usize) {
        self.asm.mov_x_imm(16, addr as u64);
        self.asm.blr(16);
    }

    fn spill(&mut self) {
        self.asm.str_w(R8, SP, 0);
        self.asm.str_w(R9, SP, 4);
        self.asm.str_w(R10, SP, 8);
        self.asm.str_w(R11, SP, 12);
    }

    fn unspill(&mut self) {
        self.asm.ldr_w(R8, SP, 0);
        self.asm.ldr_w(R9, SP, 4);
        self.asm.ldr_w(R10, SP, 8);
        self.asm.ldr_w(R11, SP, 12);
    }

    fn unspill_but(&mut self, keep: u32) {
        if keep != R8 {
            self.asm.ldr_w(R8, SP, 0);
        }
        if keep != R9 {
            self.asm.ldr_w(R9, SP, 4);
        }
        if keep != R10 {
            self.asm.ldr_w(R10, SP, 8);
        }
        if keep != R11 {
            self.asm.ldr_w(R11, SP, 12);
        }
    }

    fn acc_load(&mut self, i: usize) {
        let t = Self::accr(i);
        self.asm.ldr_w(t, CORE, Self::ro(DSP_REG_A1 + i));
        self.asm.lsl_x_imm(t, t, 32);
        self.asm.ldr_w(0, CORE, Self::ro(DSP_REG_A2 + i));
        self.asm.lsl_x_imm(0, 0, 56);
        self.asm.orr_x(t, t, 0);
        self.asm.ldr_w(0, CORE, Self::ro(DSP_REG_A0 + i));
        self.asm.lsl_x_imm(0, 0, 8);
        self.asm.orr_x(t, t, 0);
    }

    fn acc_store(&mut self, i: usize) {
        let t = Self::accr(i);
        self.asm.ubfx_x(0, t, 8, 24);
        self.asm.str_w(0, CORE, Self::ro(DSP_REG_A0 + i));
        self.asm.ubfx_x(0, t, 32, 24);
        self.asm.str_w(0, CORE, Self::ro(DSP_REG_A1 + i));
        self.asm.lsr_x_imm(0, t, 56);
        self.asm.str_w(0, CORE, Self::ro(DSP_REG_A2 + i));
    }

    fn use_acc(&mut self, i: usize) -> u32 {
        if self.acc[i] == AccState::None {
            self.acc_load(i);
            self.acc[i] = AccState::Clean;
        }
        Self::accr(i)
    }

    fn def_acc(&mut self, i: usize) {
        self.acc[i] = AccState::Dirty;
    }

    fn flush_state(&mut self, st: [AccState; 2]) {
        for (i, s) in st.into_iter().enumerate() {
            if s == AccState::Dirty {
                self.acc_store(i);
            }
        }
    }

    fn flush(&mut self) {
        self.flush_state(self.acc);
        for s in &mut self.acc {
            if *s == AccState::Dirty {
                *s = AccState::Clean;
            }
        }
    }

    fn drop_accs(&mut self) {
        self.flush();
        self.acc = [AccState::None, AccState::None];
    }

    fn exit_dyn(&mut self) {
        self.asm.mov_x(0, CTX);
        self.call_fn(h_lookup as *const () as usize);
        let go = self.asm.cbnz_x(0);
        self.asm.b_far(self.exit_code);
        let here = self.asm.pos();
        self.asm.patch(go, here);
        self.asm.br(0);
    }

    fn or_sr_imm(&mut self, bits: u32) {
        self.asm.ldr_w(12, CORE, Self::ro(DSP_REG_SR));
        self.asm.mov_w_imm(13, bits);
        self.asm.orr_w(12, 12, 13);
        self.asm.str_w(12, CORE, Self::ro(DSP_REG_SR));
    }

    fn set_l_on(&mut self, cc: Cc) {
        let stub = self.new_label();
        let back = self.new_label();
        self.b_cond(cc, stub);
        self.bind(back);
        self.deferred.push(Deferred::SetL { stub, back });
    }

    fn update_rn(&mut self, n: usize, kind: u8, cur: Option<u32>) {
        let slow = self.new_label();
        let done = self.new_label();
        self.asm.ldrh(0, CORE, Self::ro(DSP_REG_M0 + n));
        self.asm.mov_w_imm(1, 0xFFFF);
        self.asm.cmp_w(0, 1);
        self.b_cond(Cc::Ne, slow);
        if let Some(c) = cur {
            match kind {
                2 => self.asm.sub_w_imm(0, c, 1),
                3 => self.asm.add_w_imm(0, c, 1),
                _ => self.asm.mov_w(0, c),
            }
        } else {
            self.asm.ldr_w(0, CORE, Self::ro(DSP_REG_R0 + n));
            if kind == 2 {
                self.asm.sub_w_imm(0, 0, 1);
            } else if kind == 3 {
                self.asm.add_w_imm(0, 0, 1);
            }
        }
        if kind == 0 {
            self.asm.ldr_w(1, CORE, Self::ro(DSP_REG_N0 + n));
            self.asm.sub_w(0, 0, 1);
        } else if kind == 1 {
            self.asm.ldr_w(1, CORE, Self::ro(DSP_REG_N0 + n));
            self.asm.add_w(0, 0, 1);
        }
        self.asm.uxth(0, 0);
        self.asm.str_w(0, CORE, Self::ro(DSP_REG_R0 + n));
        self.bind(done);
        self.deferred.push(Deferred::UpdateRn { slow, done, n, kind });
    }

    /// Computes effective address into `dst`, returning `(is_immediate, static_addr)`.
    fn ea(&mut self, mode: u32, n: usize, dst: u32, w2: u32) -> (bool, Option<u32>) {
        match mode {
            0..=3 => {
                self.asm.ldr_w(dst, CORE, Self::ro(DSP_REG_R0 + n));
                self.update_rn(n, mode as u8, Some(dst));
                (false, None)
            }
            4 => {
                self.asm.ldr_w(dst, CORE, Self::ro(DSP_REG_R0 + n));
                (false, None)
            }
            5 => {
                let slow = self.new_label();
                let done = self.new_label();
                self.asm.ldrh(0, CORE, Self::ro(DSP_REG_M0 + n));
                self.asm.mov_w_imm(1, 0xFFFF);
                self.asm.cmp_w(0, 1);
                self.b_cond(Cc::Ne, slow);
                self.asm.ldr_w(dst, CORE, Self::ro(DSP_REG_R0 + n));
                self.asm.ldr_w(1, CORE, Self::ro(DSP_REG_N0 + n));
                self.asm.add_w(dst, dst, 1);
                self.asm.uxth(dst, dst);
                self.bind(done);
                self.deferred.push(Deferred::EaRnn { slow, done, n, dst });
                (false, None)
            }
            6 => {
                let sa = w2 & 0x00FF_FFFF;
                self.asm.mov_w_imm(dst, sa);
                (n != 0, Some(sa))
            }
            _ => {
                self.update_rn(n, 2, None);
                self.asm.ldr_w(dst, CORE, Self::ro(DSP_REG_R0 + n));
                (false, None)
            }
        }
    }

    fn rd(&mut self, space: u32, addr: u32, dst: u32) {
        let slow = self.new_label();
        let done = self.new_label();
        if space == DSP_SPACE_X {
            self.asm.cmp_w_imm(addr, DSP_MIXBUFFER_ALIAS);
            self.b_cond(Cc::Hs, slow);
            self.asm.ldr_w_idx4(dst, XRAM, addr);
        } else {
            self.asm.cmp_w_imm(addr, DSP_YRAM_SIZE as u32);
            self.b_cond(Cc::Hs, slow);
            self.asm.ldr_w_idx4(dst, YRAM, addr);
        }
        self.bind(done);
        self.deferred.push(Deferred::RdSlow { slow, done, space, addr, dst });
    }

    fn wr(&mut self, space: u32, addr: u32, val: u32, exit_after: Option<LabelId>) {
        let slow = self.new_label();
        let done = self.new_label();
        if space == DSP_SPACE_X {
            self.asm.cmp_w_imm(addr, DSP_MIXBUFFER_ALIAS);
            self.b_cond(Cc::Hs, slow);
            self.asm.str_w_idx4(val, XRAM, addr);
        } else {
            self.asm.cmp_w_imm(addr, DSP_YRAM_SIZE as u32);
            self.b_cond(Cc::Hs, slow);
            self.asm.str_w_idx4(val, YRAM, addr);
        }
        self.bind(done);
        self.deferred.push(Deferred::WrSlow { slow, done, space, addr, val, exit_after });
    }

    fn rd_static(&mut self, space: u32, addr: u32, dst: u32) {
        if space == DSP_SPACE_X && addr < DSP_MIXBUFFER_ALIAS {
            self.asm.ldr_w(dst, XRAM, 4 * addr);
        } else if space == DSP_SPACE_X
            && (DSP_MIXBUFFER_BASE..DSP_MIXBUFFER_BASE + DSP_MIXBUFFER_SIZE as u32).contains(&addr)
        {
            self.asm.ldr_w(dst, MIXBUF, 4 * (addr - DSP_MIXBUFFER_BASE));
        } else if space == DSP_SPACE_X
            && (DSP_MIXBUFFER_ALIAS..DSP_MIXBUFFER_ALIAS + DSP_MIXBUFFER_SIZE as u32)
                .contains(&addr)
        {
            self.asm.ldr_w(dst, MIXBUF, 4 * (addr - DSP_MIXBUFFER_ALIAS));
        } else if space == DSP_SPACE_Y && (addr as usize) < DSP_YRAM_SIZE {
            self.asm.ldr_w(dst, YRAM, 4 * addr);
        } else {
            self.spill();
            self.asm.mov_x(0, if space == DSP_SPACE_X { CTX } else { CORE });
            self.asm.mov_w_imm(1, addr);
            self.call_fn(if space == DSP_SPACE_X {
                h_read_x as *const () as usize
            } else {
                h_read_y as *const () as usize
            });
            self.unspill_but(dst);
            self.asm.mov_w(dst, 0);
        }
    }

    fn wr_static(&mut self, space: u32, addr: u32, val: u32) {
        if space == DSP_SPACE_X && addr < DSP_MIXBUFFER_ALIAS {
            self.asm.str_w(val, XRAM, 4 * addr);
        } else if space == DSP_SPACE_X
            && (DSP_MIXBUFFER_BASE..DSP_MIXBUFFER_BASE + DSP_MIXBUFFER_SIZE as u32).contains(&addr)
        {
            self.asm.str_w(val, MIXBUF, 4 * (addr - DSP_MIXBUFFER_BASE));
        } else if space == DSP_SPACE_X
            && (DSP_MIXBUFFER_ALIAS..DSP_MIXBUFFER_ALIAS + DSP_MIXBUFFER_SIZE as u32)
                .contains(&addr)
        {
            self.asm.str_w(val, MIXBUF, 4 * (addr - DSP_MIXBUFFER_ALIAS));
        } else if space == DSP_SPACE_Y && (addr as usize) < DSP_YRAM_SIZE {
            self.asm.str_w(val, YRAM, 4 * addr);
        } else {
            self.spill();
            self.asm.mov_w_imm(1, addr);
            self.asm.mov_w(2, val);
            if space == DSP_SPACE_X {
                self.asm.mov_x(0, CTX);
                self.call_fn(h_write_x as *const () as usize);
            } else {
                self.asm.mov_x(0, CORE);
                self.call_fn(h_write_y as *const () as usize);
            }
            self.unspill();
        }
    }

    fn s_bit(&mut self, acc_reg: u32) {
        if self.scale == 3 {
            return;
        }
        let bit: u32 = if self.scale == 1 {
            55
        } else if self.scale == 2 {
            53
        } else {
            54
        };
        let slow = self.new_label();
        let back = self.new_label();
        self.asm.ldr_w(0, CORE, Self::ro(DSP_REG_SR));
        self.tbz_x(0, 7, slow);
        self.bind(back);
        self.deferred.push(Deferred::SBit { slow, back, acc_reg, bit });
    }

    fn accu24(&mut self, i: usize, dst: u32, ly: Option<u32>) {
        let t = self.use_acc(i);
        let sat = self.new_label();
        let done = self.new_label();
        self.s_bit(t);
        let sh: u32 = if self.scale == 1 {
            33
        } else if self.scale == 2 {
            31
        } else {
            32
        };
        if self.scale == 2 {
            // Copy bit 54 into bit 55, then check bits 63..54 all equal.
            self.asm.lsl_x_imm(1, t, 1);
            self.asm.mov_x_imm(2, 1u64 << 55);
            self.asm.and_x(1, 1, 2);
            self.asm.bic_x(0, t, 2);
            self.asm.orr_x(0, 0, 1);
            self.asm.asr_x_imm(0, 0, 54);
        } else {
            self.asm.asr_x_imm(0, t, if self.scale == 1 { 56 } else { 55 });
        }
        self.asm.add_x_imm(0, 0, 1);
        self.asm.cmp_x_imm(0, 1);
        self.b_cond(Cc::Hi, sat);
        self.asm.ubfx_x(dst, t, sh, 24);
        if let Some(lo_reg) = ly {
            let lsh: u32 = if self.scale == 1 {
                9
            } else if self.scale == 2 {
                7
            } else {
                8
            };
            self.asm.ubfx_x(lo_reg, t, lsh, 24);
        }
        self.bind(done);
        self.deferred.push(Deferred::Accu24Sat { sat, done, acc_reg: t, dst, ly });
    }

    fn acc_from24(&mut self, i: usize, v: u32) {
        let t = Self::accr(i);
        self.asm.sbfx_x(t, v, 0, 24);
        self.asm.lsl_x_imm(t, t, 32);
        self.def_acc(i);
    }

    const fn is_accpart(reg: usize) -> bool {
        matches!(reg, DSP_REG_A0 | DSP_REG_A1 | DSP_REG_A2 | DSP_REG_B0 | DSP_REG_B1 | DSP_REG_B2)
    }

    const fn accpart_of(reg: usize) -> usize {
        if matches!(reg, DSP_REG_B0 | DSP_REG_B1 | DSP_REG_B2) { 1 } else { 0 }
    }

    fn src_reg(&mut self, reg: usize, dst: u32) {
        if reg == DSP_REG_A || reg == DSP_REG_B {
            self.accu24(reg & 1, dst, None);
            return;
        }
        if Self::is_accpart(reg) {
            let i = Self::accpart_of(reg);
            if self.acc[i] == AccState::Dirty {
                self.acc_store(i);
                self.acc[i] = AccState::Clean;
            }
        }
        self.asm.ldr_w(dst, CORE, Self::ro(reg));
    }

    fn dst_reg(&mut self, reg: usize, v: u32, masked: bool) {
        if reg == DSP_REG_A || reg == DSP_REG_B {
            self.acc_from24(reg & 1, v);
            return;
        }
        if Self::is_accpart(reg) {
            let i = Self::accpart_of(reg);
            self.flush();
            self.acc[i] = AccState::None;
        }
        if masked {
            let m = REGISTERS_MASK[reg];
            if m == 0 {
                self.asm.str_w(31, CORE, Self::ro(reg));
                return;
            }
            if m < 32 {
                self.asm.mov_w_imm(0, (1u32 << m) - 1);
                self.asm.and_w(v, v, 0);
                self.asm.str_w(v, CORE, Self::ro(reg));
                return;
            }
        }
        self.asm.str_w(v, CORE, Self::ro(reg));
    }

    fn eunz(&mut self, t: u32, want: u8) {
        if self.scale == 3 || want == 0 {
            return;
        }
        if (want & F_Z) != 0 {
            self.asm.cmp_x_imm(t, 0);
            self.asm.cset_w(1, Cc::Eq);
            self.asm.lsl_w_imm(1, 1, 2);
            self.asm.orr_w(FLG, FLG, 1);
        }
        let eun_mask = want & (F_E | F_U | F_N);
        if eun_mask != 0 {
            self.asm.lsr_x_imm(0, t, 53);
            if self.scale == 1 {
                self.asm.add_x_imm(0, 0, 2048);
            } else if self.scale == 2 {
                self.asm.mov_w_imm(1, 4096);
                self.asm.add_x(0, 0, 1);
            }
            self.asm.ldrb_idx(0, EUN, 0);
            if eun_mask != (F_E | F_U | F_N) {
                self.asm.mov_w_imm(1, u32::from(eun_mask));
                self.asm.and_w(0, 0, 1);
            }
            self.asm.orr_w(FLG, FLG, 0);
        }
    }

    fn sr_merge(&mut self, mask: u8) {
        if mask == 0 {
            return;
        }
        self.asm.ldr_w(1, CORE, Self::ro(DSP_REG_SR));
        self.asm.mov_w_imm(2, u32::from(mask));
        self.asm.bic_w(1, 1, 2);
        self.asm.orr_w(1, 1, FLG);
        self.asm.str_w(1, CORE, Self::ro(DSP_REG_SR));
    }

    fn flags_out(&mut self, res: u32, w: u8) {
        self.eunz(res, w);
        self.sr_merge(w);
    }

    fn rnd(&mut self, t: u32, of_reg: Option<u32>) {
        if (self.scale & 1) != 0 {
            let skip = self.new_label();
            self.asm.mov_x_imm(0, 1u64 << 32);
            self.asm.adds_x(t, t, 0);
            if let Some(r) = of_reg {
                self.asm.cset_w(r, Cc::Vs);
            }
            self.cbnz_w(t, skip);
            self.tbnz_x(t, 32, skip);
            self.asm.mov_x_imm(0, 1u64 << 33);
            self.asm.bic_x(t, t, 0);
            self.bind(skip);
            self.asm.lsr_x_imm(t, t, 33);
            self.asm.lsl_x_imm(t, t, 33);
            return;
        }
        if self.scale == 2 {
            let keep2 = self.new_label();
            self.asm.mov_x_imm(0, 1u64 << 30);
            self.asm.adds_x(t, t, 0);
            if let Some(r) = of_reg {
                self.asm.cset_w(r, Cc::Vs);
            }
            self.asm.mov_w_imm(1, 0x8000_0000);
            self.asm.and_w(0, t, 1);
            self.asm.mov_w_imm(1, 0x7FFF_FF00);
            self.asm.tst_w(t, 1);
            self.b_cond(Cc::Ne, keep2);
            self.asm.mov_w_imm(0, 0);
            self.bind(keep2);
            self.asm.lsr_x_imm(t, t, 32);
            self.asm.lsl_x_imm(t, t, 32);
            self.asm.orr_x(t, t, 0);
            return;
        }
        let keep = self.new_label();
        self.asm.mov_x_imm(0, 0x0000_0000_8000_0000);
        self.asm.adds_x(t, t, 0);
        if let Some(r) = of_reg {
            self.asm.cset_w(r, Cc::Vs);
        }
        self.cbnz_w(t, keep);
        self.asm.mov_x_imm(0, 1u64 << 32);
        self.asm.bic_x(t, t, 0);
        self.bind(keep);
        self.asm.lsr_x_imm(t, t, 32);
        self.asm.lsl_x_imm(t, t, 32);
    }

    fn sm_sat(&mut self, t: u32, rounded: bool, w: u8) {
        if !self.sm {
            return;
        }
        let slow = self.new_label();
        let back = self.new_label();
        self.asm.asr_x_imm(0, t, 55);
        self.asm.add_x_imm(0, 0, 1);
        self.asm.cmp_x_imm(0, 1);
        self.b_cond(Cc::Hi, slow);
        self.bind(back);
        self.deferred.push(Deferred::SmSat { slow, back, acc_reg: t, rounded, w });
    }

    /// Loads the 56-bit left-aligned ALU source operand into `x1`.
    fn alu_src(&mut self, op: u32, d: usize) {
        if op < 0x20 {
            let other = self.use_acc(d ^ 1);
            self.asm.mov_x(1, other);
        } else if op < 0x40 {
            let (hi, lo) =
                if op >= 0x30 { (DSP_REG_Y1, DSP_REG_Y0) } else { (DSP_REG_X1, DSP_REG_X0) };
            self.asm.ldr_w(1, CORE, Self::ro(hi));
            self.asm.sbfx_x(1, 1, 0, 24);
            self.asm.lsl_x_imm(1, 1, 32);
            self.asm.ldr_w(2, CORE, Self::ro(lo));
            self.asm.lsl_x_imm(2, 2, 8);
            self.asm.orr_x(1, 1, 2);
        } else {
            const SRC: [usize; 4] = [DSP_REG_X0, DSP_REG_Y0, DSP_REG_X1, DSP_REG_Y1];
            self.asm.ldr_w(1, CORE, Self::ro(SRC[((op >> 4) & 3) as usize]));
            self.asm.sbfx_x(1, 1, 0, 24);
            self.asm.lsl_x_imm(1, 1, 32);
        }
    }

    /// `what`: 0 = ADD, 1 = SUB, 2 = CMP. Source operand already in `x1`.
    fn alu_addsub_with_x1(&mut self, d: usize, what: u8, live: u8) {
        let w = (F_E | F_U | F_N | F_Z | F_V | F_C) & live;
        let t = self.use_acc(d);
        let res = if what == 2 { 5 } else { t };
        if w != 0 {
            self.asm.mov_w_imm(FLG, 0);
        }
        if what == 0 {
            self.asm.adds_x(res, t, 1);
        } else {
            self.asm.subs_x(res, t, 1);
        }
        if (w & F_C) != 0 {
            self.asm.cset_w(FLG, if what == 0 { Cc::Hs } else { Cc::Lo });
        }
        if (w & F_V) != 0 {
            self.asm.cset_w(0, Cc::Vs);
            self.asm.lsl_w_imm(0, 0, 1);
            self.asm.orr_w(FLG, FLG, 0);
        }
        self.set_l_on(Cc::Vs);
        self.sm_sat(res, false, w);
        self.flags_out(res, w);
        if what != 2 {
            self.def_acc(d);
        }
    }

    fn alu_addsub(&mut self, op: u32, d: usize, what: u8, live: u8) {
        self.alu_src(op, d);
        self.alu_addsub_with_x1(d, what, live);
    }

    fn alu_native(&mut self, op: u32, live: u8) {
        let d = ((op >> 3) & 1) as usize;
        if op >= 0x80 {
            const PAIRS: [[usize; 2]; 8] = [
                [DSP_REG_X0, DSP_REG_X0],
                [DSP_REG_Y0, DSP_REG_Y0],
                [DSP_REG_X1, DSP_REG_X0],
                [DSP_REG_Y1, DSP_REG_Y0],
                [DSP_REG_X0, DSP_REG_Y1],
                [DSP_REG_Y0, DSP_REG_X0],
                [DSP_REG_X1, DSP_REG_Y0],
                [DSP_REG_Y1, DSP_REG_X1],
            ];
            let pr = ((op >> 4) & 7) as usize;
            let kk = op & 7;
            let minus = (kk & 4) != 0;
            let round = (kk & 1) != 0;
            let mac = (kk & 2) != 0;
            let w = (F_E | F_U | F_N | F_Z | F_V) & live;
            if mac {
                self.use_acc(d);
            }
            self.asm.ldr_w(0, CORE, Self::ro(PAIRS[pr][0]));
            self.asm.lsl_w_imm(0, 0, 8);
            if PAIRS[pr][1] == PAIRS[pr][0] {
                self.asm.smull(0, 0, 0);
            } else {
                self.asm.ldr_w(1, CORE, Self::ro(PAIRS[pr][1]));
                self.asm.lsl_w_imm(1, 1, 8);
                self.asm.smull(0, 0, 1);
            }
            self.asm.asr_x_imm(0, 0, 7);
            if minus {
                self.asm.neg_x(0, 0);
            }
            if w != 0 {
                self.asm.mov_w_imm(FLG, 0);
            }
            let t = Self::accr(d);
            if mac && round {
                self.asm.adds_x(t, t, 0);
                self.asm.cset_w(2, Cc::Vs);
                self.rnd(t, Some(3));
                self.asm.eor_w(2, 2, 3);
                if (w & F_V) != 0 {
                    self.asm.lsl_w_imm(0, 2, 1);
                    self.asm.orr_w(FLG, FLG, 0);
                }
                self.asm.cmp_w_imm(2, 0);
                self.set_l_on(Cc::Ne);
            } else if mac {
                self.asm.adds_x(t, t, 0);
                if (w & F_V) != 0 {
                    self.asm.cset_w(0, Cc::Vs);
                    self.asm.lsl_w_imm(0, 0, 1);
                    self.asm.orr_w(FLG, FLG, 0);
                }
                self.set_l_on(Cc::Vs);
            } else {
                self.asm.mov_x(t, 0);
                if round {
                    self.rnd(t, None);
                }
            }
            self.sm_sat(t, round, w);
            self.def_acc(d);
            self.flags_out(t, w);
            return;
        }
        if op >= 0x40 {
            const SRC: [usize; 4] = [DSP_REG_X0, DSP_REG_Y0, DSP_REG_X1, DSP_REG_Y1];
            match op & 7 {
                0 => self.alu_addsub(op, d, 0, live),
                4 => self.alu_addsub(op, d, 1, live),
                5 => self.alu_addsub(op, d, 2, live),
                1 => {
                    let t = Self::accr(d);
                    self.asm.ldr_w(0, CORE, Self::ro(SRC[((op >> 4) & 3) as usize]));
                    self.asm.sbfx_x(t, 0, 0, 24);
                    self.asm.lsl_x_imm(t, t, 32);
                    self.def_acc(d);
                }
                k => {
                    let w = (F_N | F_Z | F_V) & live;
                    let t = self.use_acc(d);
                    self.asm.ldr_w(1, CORE, Self::ro(SRC[((op >> 4) & 3) as usize]));
                    self.asm.lsl_x_imm(1, 1, 32);
                    if k == 2 {
                        self.asm.orr_x(t, t, 1);
                    } else if k == 3 {
                        self.asm.eor_x(t, t, 1);
                    } else {
                        self.asm.mov_x_imm(2, 0xFF00_0000_FFFF_FFFF);
                        self.asm.orr_x(1, 1, 2);
                        self.asm.and_x(t, t, 1);
                    }
                    self.def_acc(d);
                    if w != 0 {
                        self.asm.mov_w_imm(FLG, 0);
                        self.asm.ubfx_x(0, t, 32, 24);
                        if (w & F_Z) != 0 {
                            self.asm.cmp_w_imm(0, 0);
                            self.asm.cset_w(2, Cc::Eq);
                            self.asm.lsl_w_imm(2, 2, 2);
                            self.asm.orr_w(FLG, FLG, 2);
                        }
                        if (w & F_N) != 0 {
                            self.asm.lsr_w_imm(0, 0, 23);
                            self.asm.lsl_w_imm(0, 0, 3);
                            self.asm.orr_w(FLG, FLG, 0);
                        }
                        self.sr_merge(w);
                    }
                }
            }
            return;
        }
        match op {
            0x00 => {}
            0x01 | 0x09 => {
                let other = self.use_acc(d ^ 1);
                self.asm.mov_x(Self::accr(d), other);
                self.def_acc(d);
            }
            0x03 | 0x0B => {
                let w = (F_E | F_U | F_N | F_Z | F_V) & live;
                if w == 0 {
                    return;
                }
                let t = self.use_acc(d);
                self.asm.mov_w_imm(FLG, 0);
                self.flags_out(t, w);
            }
            0x05 | 0x0D => self.alu_addsub(op, d, 2, live),
            0x10 | 0x18 | 0x20 | 0x28 | 0x30 | 0x38 => self.alu_addsub(op, d, 0, live),
            0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C => self.alu_addsub(op, d, 1, live),
            0x11 | 0x19 => {
                let w = (F_E | F_U | F_N | F_Z | F_V) & live;
                let t = self.use_acc(d);
                if w != 0 {
                    self.asm.mov_w_imm(FLG, 0);
                }
                self.rnd(t, Some(2));
                self.def_acc(d);
                if (w & F_V) != 0 {
                    self.asm.lsl_w_imm(0, 2, 1);
                    self.asm.orr_w(FLG, FLG, 0);
                }
                self.asm.cmp_w_imm(2, 0);
                self.set_l_on(Cc::Ne);
                self.sm_sat(t, true, w);
                self.flags_out(t, w);
            }
            0x13 | 0x1B => {
                let w = (F_E | F_U | F_N | F_Z | F_V) & live;
                let t = Self::accr(d);
                self.asm.mov_x_imm(t, 0);
                self.def_acc(d);
                if w != 0 {
                    self.asm.mov_w_imm(FLG, u32::from(w & (F_U | F_Z)));
                    self.sr_merge(w);
                }
            }
            0x32 | 0x3A => {
                // ASL #1: `adds t, t, t` sets C = old bit 63, V = old bit 63 ^ old bit 62.
                let w = (F_E | F_U | F_N | F_Z | F_V | F_C) & live;
                let t = self.use_acc(d);
                if w != 0 {
                    self.asm.mov_w_imm(FLG, 0);
                }
                self.asm.adds_x(t, t, t);
                if (w & F_C) != 0 {
                    self.asm.cset_w(FLG, Cc::Hs);
                }
                if (w & F_V) != 0 {
                    self.asm.cset_w(0, Cc::Vs);
                    self.asm.lsl_w_imm(0, 0, 1);
                    self.asm.orr_w(FLG, FLG, 0);
                }
                self.set_l_on(Cc::Vs);
                self.sm_sat(t, false, w);
                self.def_acc(d);
                self.flags_out(t, w);
            }
            0x22 | 0x2A => {
                // ASR #1: carry is old bit 8.
                let w = (F_E | F_U | F_N | F_Z | F_V | F_C) & live;
                let t = self.use_acc(d);
                if w != 0 {
                    if (w & F_C) != 0 {
                        self.asm.ubfx_x(FLG, t, 8, 1);
                    } else {
                        self.asm.mov_w_imm(FLG, 0);
                    }
                }
                self.asm.asr_x_imm(t, t, 9);
                self.asm.lsl_x_imm(t, t, 8);
                self.sm_sat(t, false, w);
                self.def_acc(d);
                self.flags_out(t, w);
            }
            0x26 | 0x2E | 0x36 | 0x3E => {
                // ABS (0x26/0x2E) or NEG (0x36/0x3E).
                let w = (F_E | F_U | F_N | F_Z | F_V) & live;
                let t = self.use_acc(d);
                if w != 0 {
                    self.asm.mov_w_imm(FLG, 0);
                }
                if op == 0x36 || op == 0x3E {
                    self.asm.negs_x(t, t);
                    self.asm.cset_w(2, Cc::Vs);
                } else {
                    self.asm.negs_x(0, t);
                    self.asm.cset_w(2, Cc::Vs);
                    self.asm.cmp_x_imm(t, 0);
                    self.asm.csel_x(t, 0, t, Cc::Mi);
                }
                self.def_acc(d);
                if (w & F_V) != 0 {
                    self.asm.lsl_w_imm(0, 2, 1);
                    self.asm.orr_w(FLG, FLG, 0);
                }
                self.asm.cmp_w_imm(2, 0);
                self.set_l_on(Cc::Ne);
                self.sm_sat(t, false, w);
                self.flags_out(t, w);
            }
            _ => unreachable!("non-native ALU opcode passed to alu_native: {op:#x}"),
        }
    }

    fn alu(&mut self, op: u32, live: u8) {
        if alu_writes(op) != 0xFF {
            self.alu_native(op, live);
            return;
        }
        self.spill();
        self.drop_accs();
        self.asm.mov_x(0, CORE);
        self.asm.mov_w_imm(1, op);
        self.asm.mov_w_imm(2, u32::from(self.sm));
        self.call_fn(h_alu as *const () as usize);
        self.unspill();
    }

    fn pm(&mut self, w: u32, w2: u32, live: u8) {
        let t = (w >> 20) & 0xF;
        let op = w & 0xFF;
        if t == 0 {
            let memspace = (w >> 15) & 1;
            let numreg = ((w >> 16) & 1) as usize;
            let (_imm, st) = self.ea((w >> 11) & 7, ((w >> 8) & 7) as usize, R10, w2);
            self.accu24(numreg, R8, None);
            self.asm.ldr_w(R9, CORE, Self::ro(DSP_REG_X0 + ((memspace as usize) << 1)));
            self.alu(op, live);
            if let Some(sa) = st {
                self.wr_static(memspace, sa, R8);
            } else {
                self.wr(memspace, R10, R8, None);
            }
            self.acc_from24(numreg, R9);
            return;
        }
        if t == 1 {
            const XR: [usize; 4] = [DSP_REG_X0, DSP_REG_X1, DSP_REG_A, DSP_REG_B];
            const YR: [usize; 4] = [DSP_REG_Y0, DSP_REG_Y1, DSP_REG_A, DSP_REG_B];
            let (imm, st) = self.ea((w >> 11) & 7, ((w >> 8) & 7) as usize, R10, w2);
            let memspace = (w >> 14) & 1;
            let numreg1 = if memspace != 0 {
                YR[((w >> 16) & 3) as usize]
            } else {
                XR[((w >> 18) & 3) as usize]
            };
            let write1 = ((w >> 15) & 1) != 0;
            if write1 {
                if imm {
                    self.asm.mov_w(R8, R10);
                } else if let Some(sa) = st {
                    self.rd_static(memspace, sa, R8);
                } else {
                    self.rd(memspace, R10, R8);
                }
            } else {
                self.src_reg(numreg1, R8);
            }
            let s2 = if memspace != 0 { (w >> 19) & 1 } else { (w >> 17) & 1 } as usize;
            self.accu24(s2, R9, None);
            self.alu(op, live);
            if write1 {
                if numreg1 == DSP_REG_A || numreg1 == DSP_REG_B {
                    self.acc_from24(numreg1 & 1, R8);
                } else {
                    self.asm.str_w(R8, CORE, Self::ro(numreg1));
                }
            } else if let Some(sa) = st {
                self.wr_static(memspace, sa, R8);
            } else {
                self.wr(memspace, R10, R8, None);
            }
            let d2 = if memspace != 0 {
                DSP_REG_X0 + (((w >> 18) & 1) as usize)
            } else {
                DSP_REG_Y0 + (((w >> 16) & 1) as usize)
            };
            self.asm.str_w(R9, CORE, Self::ro(d2));
            return;
        }
        if t == 2 || t == 3 {
            if t == 2 && (w & 0x00FF_FF00) == 0x0020_0000 {
                self.alu(op, live);
                return;
            }
            if t == 2 && (w & 0x00FF_E000) == 0x0020_4000 {
                let e = (w >> 8) & 0x1F;
                let _ = self.ea((e >> 3) & 7, (e & 7) as usize, R10, w2);
                self.alu(op, live);
                return;
            }
            if t == 2 && (w & 0x00FC_0000) == 0x0020_0000 {
                let srcreg = ((w >> 13) & 0x1F) as usize;
                let dstreg = ((w >> 8) & 0x1F) as usize;
                self.src_reg(srcreg, R8);
                self.alu(op, live);
                self.dst_reg(dstreg, R8, true);
                return;
            }
            self.alu(op, live);
            let dstreg = ((w >> 16) & 0x1F) as usize;
            let mut v = (w >> 8) & 0xFF;
            if (DSP_REG_X0..=DSP_REG_B).contains(&dstreg)
                && !(DSP_REG_A0..=DSP_REG_B1).contains(&dstreg)
            {
                v <<= 16;
            }
            self.asm.mov_w_imm(R8, v);
            if dstreg == DSP_REG_A || dstreg == DSP_REG_B {
                self.acc_from24(dstreg & 1, R8);
            } else {
                self.dst_reg(dstreg, R8, true);
            }
            return;
        }
        if t == 4 && (w & 0x00F4_0000) == 0x0040_0000 {
            let value = (w >> 8) & 0x3F;
            let st = if (w & (1 << 14)) != 0 {
                self.ea((w >> 11) & 7, ((w >> 8) & 7) as usize, R10, w2).1
            } else {
                self.asm.mov_w_imm(R10, value);
                Some(value)
            };
            let numreg = (((w >> 16) & 3) | ((w >> 17) & 4)) as usize;
            let wrd = ((w >> 15) & 1) != 0;
            if wrd {
                if let Some(sa) = st {
                    self.rd_static(DSP_SPACE_X, sa, R8);
                    self.rd_static(DSP_SPACE_Y, sa, R9);
                } else {
                    self.rd(DSP_SPACE_X, R10, R8);
                    self.rd(DSP_SPACE_Y, R10, R9);
                }
            } else {
                match numreg {
                    0 | 1 => {
                        let acc_r = self.use_acc(numreg);
                        self.s_bit(acc_r);
                        self.asm.ubfx_x(R8, acc_r, 32, 24);
                        self.asm.ubfx_x(R9, acc_r, 8, 24);
                    }
                    2 => {
                        self.asm.ldr_w(R8, CORE, Self::ro(DSP_REG_X1));
                        self.asm.ldr_w(R9, CORE, Self::ro(DSP_REG_X0));
                    }
                    3 => {
                        self.asm.ldr_w(R8, CORE, Self::ro(DSP_REG_Y1));
                        self.asm.ldr_w(R9, CORE, Self::ro(DSP_REG_Y0));
                    }
                    4 | 5 => self.accu24(numreg & 1, R8, Some(R9)),
                    6 => {
                        self.accu24(0, R8, None);
                        self.accu24(1, R9, None);
                    }
                    _ => {
                        self.accu24(1, R8, None);
                        self.accu24(0, R9, None);
                    }
                }
            }
            self.alu(op, live);
            if wrd {
                match numreg {
                    0 | 1 => {
                        let acc_r = self.use_acc(numreg);
                        self.asm.lsr_x_imm(acc_r, acc_r, 56);
                        self.asm.lsl_x_imm(acc_r, acc_r, 56);
                        self.asm.lsl_x_imm(0, R8, 32);
                        self.asm.orr_x(acc_r, acc_r, 0);
                        self.asm.lsl_x_imm(0, R9, 8);
                        self.asm.orr_x(acc_r, acc_r, 0);
                        self.def_acc(numreg);
                    }
                    2 => {
                        self.asm.str_w(R8, CORE, Self::ro(DSP_REG_X1));
                        self.asm.str_w(R9, CORE, Self::ro(DSP_REG_X0));
                    }
                    3 => {
                        self.asm.str_w(R8, CORE, Self::ro(DSP_REG_Y1));
                        self.asm.str_w(R9, CORE, Self::ro(DSP_REG_Y0));
                    }
                    4 | 5 => {
                        let acc_r = Self::accr(numreg & 1);
                        self.asm.sbfx_x(acc_r, R8, 0, 24);
                        self.asm.lsl_x_imm(acc_r, acc_r, 32);
                        self.asm.lsl_x_imm(0, R9, 8);
                        self.asm.orr_x(acc_r, acc_r, 0);
                        self.def_acc(numreg & 1);
                    }
                    6 => {
                        self.acc_from24(0, R8);
                        self.acc_from24(1, R9);
                    }
                    _ => {
                        self.acc_from24(1, R8);
                        self.acc_from24(0, R9);
                    }
                }
            } else if let Some(sa) = st {
                self.wr_static(DSP_SPACE_X, sa, R8);
                self.wr_static(DSP_SPACE_Y, sa, R9);
            } else {
                self.wr(DSP_SPACE_X, R10, R8, None);
                self.wr(DSP_SPACE_Y, R10, R9, None);
            }
            return;
        }
        if (4..=7).contains(&t) {
            let value = (w >> 8) & 0x3F;
            let (imm, st) = if (w & (1 << 14)) != 0 {
                self.ea((w >> 11) & 7, ((w >> 8) & 7) as usize, R10, w2)
            } else {
                (false, Some(value))
            };
            let memspace = (w >> 19) & 1;
            let numreg = (((w >> 16) & 7) | ((w >> 17) & (3 << 3))) as usize;
            let wrd = ((w >> 15) & 1) != 0;
            if wrd {
                if imm {
                    self.asm.mov_w_imm(R8, st.unwrap_or(0));
                } else if let Some(sa) = st {
                    self.rd_static(memspace, sa, R8);
                } else {
                    self.rd(memspace, R10, R8);
                }
            } else {
                self.src_reg(numreg, R8);
            }
            self.alu(op, live);
            if wrd {
                self.dst_reg(numreg, R8, true);
            } else if let Some(sa) = st {
                self.wr_static(memspace, sa, R8);
            } else {
                self.wr(memspace, R10, R8, None);
            }
            return;
        }

        // Dual X/Y memory parallel move (pm_8).
        let mut ea1 = (w >> 8) & 0x1F;
        if (ea1 >> 3) == 0 {
            ea1 |= 1 << 5;
        }
        let mut ea2 = ((w >> 13) & 3) | ((w >> 17) & (3 << 3));
        if (ea1 & (1 << 2)) == 0 {
            ea2 |= 1 << 2;
        }
        if (ea2 >> 3) == 0 {
            ea2 |= 1 << 5;
        }
        let _ = self.ea((ea1 >> 3) & 7, (ea1 & 7) as usize, R10, w2);
        let _ = self.ea((ea2 >> 3) & 7, (ea2 & 7) as usize, R11, w2);
        const XR: [usize; 4] = [DSP_REG_X0, DSP_REG_X1, DSP_REG_A, DSP_REG_B];
        const YR: [usize; 4] = [DSP_REG_Y0, DSP_REG_Y1, DSP_REG_A, DSP_REG_B];
        let numreg1 = XR[((w >> 18) & 3) as usize];
        let numreg2 = YR[((w >> 16) & 3) as usize];
        let w1 = ((w >> 15) & 1) != 0;
        let w2b = ((w >> 22) & 1) != 0;
        if w1 {
            self.rd(DSP_SPACE_X, R10, R8);
        } else {
            self.src_reg(numreg1, R8);
        }
        if w2b {
            self.rd(DSP_SPACE_Y, R11, R9);
        } else {
            self.src_reg(numreg2, R9);
        }
        self.alu(op, live);
        if w1 {
            if numreg1 == DSP_REG_A || numreg1 == DSP_REG_B {
                self.acc_from24(numreg1 & 1, R8);
            } else {
                self.asm.str_w(R8, CORE, Self::ro(numreg1));
            }
        } else {
            self.wr(DSP_SPACE_X, R10, R8, None);
        }
        if w2b {
            if numreg2 == DSP_REG_A || numreg2 == DSP_REG_B {
                self.acc_from24(numreg2 & 1, R9);
            } else {
                self.asm.str_w(R9, CORE, Self::ro(numreg2));
            }
        } else {
            self.wr(DSP_SPACE_Y, R11, R9, None);
        }
    }

    fn write_reg(&mut self, numreg: usize, v: u32) {
        if numreg == DSP_REG_A || numreg == DSP_REG_B {
            let i = numreg & 1;
            self.flush();
            self.acc[i] = AccState::None;
            self.asm.str_w(31, CORE, Self::ro(DSP_REG_A0 + i));
            self.asm.str_w(v, CORE, Self::ro(DSP_REG_A1 + i));
            self.asm.lsl_w_imm(0, v, 8);
            self.asm.asr_w_imm(0, 0, 31);
            self.asm.mov_w_imm(1, 0xFF);
            self.asm.and_w(0, 0, 1);
            self.asm.str_w(0, CORE, Self::ro(DSP_REG_A2 + i));
            return;
        }
        self.dst_reg(numreg, v, true);
    }

    fn warm_up(&mut self) {
        for i in 0..2 {
            if self.acc[i] == AccState::None {
                self.acc_load(i);
            }
        }
    }

    fn back_edge(&mut self) {
        self.warm_up();
        self.b(self.loop_head);
    }

    fn transfer_plain(&mut self, to: u32) {
        self.transfer_plain_mode(to, self.mode);
    }

    fn transfer_plain_mode(&mut self, to: u32, target_mode: usize) {
        if to == self.pc0 && target_mode == self.mode {
            self.back_edge();
            return;
        }
        if (to as usize) < DSP_PRAM_SIZE {
            self.warm_up();
            let w = self.warm_table[target_mode][to as usize];
            if !w.is_null() {
                self.asm.b_far(w as usize);
                return;
            }
        } else {
            self.flush_state(self.acc);
        }
        // Single-word patchable branch; initially branches to the immediately following link stub.
        let site_pos = self.asm.b();
        let stub_pos = self.asm.pos();
        self.asm.patch(site_pos, stub_pos);
        if (to as usize) < DSP_PRAM_SIZE {
            self.acc_store(0);
            self.acc_store(1);
        }
        self.asm.mov_w_imm(0, to);
        self.asm.str_w(0, CORE, OFF_PC as u32);
        if (to as usize) < DSP_PRAM_SIZE {
            let site_abs = self.asm.abs_addr(site_pos) as u64;
            self.asm.mov_x(0, CTX);
            self.asm.mov_x_imm(1, site_abs);
            self.call_fn(h_link as *const () as usize);
            let go = self.asm.cbnz_x(0);
            self.asm.b_far(self.exit_code);
            let here = self.asm.pos();
            self.asm.patch(go, here);
            self.asm.br(0);
        } else {
            self.asm.b_far(self.exit_code);
        }
    }

    fn transfer(&mut self, to: u32) {
        let la = to.wrapping_sub(1) & 0x00FF_FFFF;
        if to >= 1 && la <= 0xFFFF && self.la_cand[la as usize] != 0 {
            let plain = self.new_label();
            let end = self.new_label();
            self.asm.ldr_w(0, CORE, Self::ro(DSP_REG_SR));
            self.tbz_x(0, 15, plain); // SR_LF = bit 15
            self.asm.ldr_w(0, CORE, Self::ro(DSP_REG_LA));
            self.asm.mov_w_imm(1, la);
            self.asm.cmp_w(0, 1);
            self.b_cond(Cc::Ne, plain);
            self.asm.ldr_w(0, CORE, Self::ro(DSP_REG_LC));
            self.asm.sub_w_imm(0, 0, 1);
            self.asm.uxth(0, 0);
            self.asm.str_w(0, CORE, Self::ro(DSP_REG_LC));
            self.cbz_w(0, end);

            let other = self.new_label();
            self.asm.ldr_w(0, CORE, Self::ro(DSP_REG_SSH));
            self.asm.mov_w_imm(1, self.pc0);
            self.asm.cmp_w(0, 1);
            self.b_cond(Cc::Ne, other);
            if self.inner_ok {
                self.warm_up();
                self.b(self.inner_head);
            } else {
                self.back_edge();
            }
            self.bind(other);
            let start = self.la_start[la as usize];
            if start != 0 && start != self.pc0 && (start as usize) < DSP_PRAM_SIZE {
                let elsewhere = self.new_label();
                self.asm.mov_w_imm(1, start);
                self.asm.cmp_w(0, 1);
                self.b_cond(Cc::Ne, elsewhere);
                self.transfer_plain(start);
                self.bind(elsewhere);
            }
            self.asm.str_w(0, CORE, OFF_PC as u32);
            self.flush_state(self.acc);
            self.exit_dyn();

            self.bind(end);
            if self.inner_ok {
                self.bind(self.inner_end);
            }
            let bad = self.new_label();
            let slow = self.new_label();
            let fine = self.new_label();
            self.asm.ldr_w(0, CORE, Self::ro(DSP_REG_SP));
            self.asm.mov_w_imm(1, 15);
            self.asm.and_w(1, 0, 1); // w1 = sp & 15
            self.asm.cmp_w_imm(1, 2);
            self.b_cond(Cc::Lo, slow);
            self.asm.sub_w_imm(0, 0, 2);
            self.asm.str_w(0, CORE, Self::ro(DSP_REG_SP));
            self.asm.ldr_w(2, CORE, Self::ro(DSP_REG_SSL));
            self.asm.mov_w_imm(3, SR_LF);
            self.asm.and_w(2, 2, 3); // w2 = SSL & SR_LF
            self.asm.ldr_w(5, CORE, Self::ro(DSP_REG_SR));
            self.asm.bic_w(5, 5, 3);
            self.asm.orr_w(5, 5, 2);
            self.asm.str_w(5, CORE, Self::ro(DSP_REG_SR));
            // Pop LA/LC from stack[sp - 1], SSH/SSL from stack[sp - 2].
            self.asm.add_x_imm(6, CORE, OFF_SSH as u32);
            self.asm.add_x_imm(7, CORE, OFF_SSL as u32);
            self.asm.sub_w_imm(5, 1, 1); // w5 = rcx - 1
            self.asm.ldr_w_idx4(0, 6, 5); // w0 = new LA
            self.asm.str_w(0, CORE, Self::ro(DSP_REG_LA));
            self.asm.ldr_w_idx4(3, 7, 5);
            self.asm.str_w(3, CORE, Self::ro(DSP_REG_LC));
            self.asm.sub_w_imm(5, 1, 2); // w5 = rcx - 2
            self.asm.ldr_w_idx4(3, 6, 5);
            self.asm.str_w(3, CORE, Self::ro(DSP_REG_SSH));
            self.asm.ldr_w_idx4(3, 7, 5);
            self.asm.str_w(3, CORE, Self::ro(DSP_REG_SSL));
            self.cbz_w(2, fine);
            self.asm.uxth(0, 0);
            self.asm.mov_x_imm(3, self.la_cand.as_ptr() as u64);
            self.asm.ldrb_idx(3, 3, 0);
            self.cbz_w(3, bad);
            self.bind(fine);
            self.transfer_plain(to);
            self.bind(slow);
            self.asm.mov_x(0, CTX);
            self.asm.mov_w_imm(1, self.mode as u32);
            self.call_fn(h_loop_end as *const () as usize);
            self.cbnz_w(0, fine);
            self.bind(bad);
            self.flush_state(self.acc);
            self.asm.mov_w_imm(0, to);
            self.asm.str_w(0, CORE, OFF_PC as u32);
            self.asm.b_far(self.exit_code);
            self.bind(plain);
        }
        self.transfer_plain(to);
    }

    fn jcc_dsp(&mut self, cc: u32, lbl: LabelId) {
        self.asm.ldr_w(0, CORE, Self::ro(DSP_REG_SR));
        let neg = cc >= 8;
        match cc & 7 {
            0 => {
                // C (bit 0)
                if neg {
                    self.tbnz_x(0, 0, lbl);
                } else {
                    self.tbz_x(0, 0, lbl);
                }
            }
            2 => {
                // Z (bit 2)
                if neg {
                    self.tbnz_x(0, 2, lbl);
                } else {
                    self.tbz_x(0, 2, lbl);
                }
            }
            3 => {
                // N (bit 3)
                if neg {
                    self.tbnz_x(0, 3, lbl);
                } else {
                    self.tbz_x(0, 3, lbl);
                }
            }
            5 => {
                // E (bit 5)
                if neg {
                    self.tbnz_x(0, 5, lbl);
                } else {
                    self.tbz_x(0, 5, lbl);
                }
            }
            6 => {
                // L (bit 6)
                if neg {
                    self.tbnz_x(0, 6, lbl);
                } else {
                    self.tbz_x(0, 6, lbl);
                }
            }
            1 => {
                // GE/LT: (N ^ V) in bit 1
                self.asm.lsr_w_imm(1, 0, 2);
                self.asm.eor_w(1, 1, 0);
                if neg {
                    self.tbnz_x(1, 1, lbl);
                } else {
                    self.tbz_x(1, 1, lbl);
                }
            }
            7 => {
                // GT/LE: (Z | (N ^ V)) in bit 1
                self.asm.lsr_w_imm(1, 0, 2);
                self.asm.eor_w(1, 1, 0);
                self.asm.lsr_w_imm(2, 0, 1);
                self.asm.orr_w(1, 1, 2);
                if neg {
                    self.tbnz_x(1, 1, lbl);
                } else {
                    self.tbz_x(1, 1, lbl);
                }
            }
            _ => {
                // NN/NR (cc & 7 == 4): Z | ((!U) & (!E)) in bit 2
                self.asm.mvn_w(1, 0);
                self.asm.lsr_w_imm(2, 1, 1);
                self.asm.and_w(1, 1, 2);
                self.asm.lsr_w_imm(1, 1, 2);
                self.asm.orr_w(1, 1, 0);
                if neg {
                    self.tbnz_x(1, 2, lbl);
                } else {
                    self.tbz_x(1, 2, lbl);
                }
            }
        }
    }

    fn emit_ins(&mut self, ins: &Ins, block: &[Ins], idx: usize) {
        let next = ins.pc.wrapping_add(ins.len);
        match ins.kind {
            Kind::Nop => {}
            Kind::Pm => self.pm(ins.w, ins.w2, ins.live),
            Kind::Rep => {
                let lp = self.new_label();
                self.asm.ldr_w(0, CORE, Self::ro(DSP_REG_LC));
                self.asm.str_w(0, CORE, Self::ro(DSP_REG_LCSAVE));
                if ins.count > 1 {
                    let extra = ins.count - 1;
                    if extra < 4096 {
                        self.asm.subs_x_imm(BUDGET, BUDGET, extra);
                    } else {
                        self.asm.mov_w_imm(0, extra);
                        self.asm.subs_x(BUDGET, BUDGET, 0);
                    }
                }
                self.asm.mov_w_imm(REP_CNT, ins.count);
                for i in 0..2 {
                    self.use_acc(i);
                    self.acc[i] = AccState::Dirty;
                }
                self.bind(lp);
                self.pm(ins.iw, ins.iw2, ins.live);
                for i in 0..2 {
                    if self.acc[i] == AccState::None {
                        self.acc_load(i);
                    }
                    self.acc[i] = AccState::Dirty;
                }
                self.asm.sub_w_imm(REP_CNT, REP_CNT, 1);
                self.cbnz_w(REP_CNT, lp);
                self.asm.ldr_w(0, CORE, Self::ro(DSP_REG_LCSAVE));
                self.asm.str_w(0, CORE, Self::ro(DSP_REG_LC));
            }
            Kind::MoveXyImm => {
                let w = ins.w;
                let xxx = (((w >> 11) & 0x3F) << 1) + ((w >> 6) & 1);
                let read_to_reg = ((w >> 4) & 1) != 0;
                let n = ((w >> 8) & 7) as usize;
                let numreg = (w & 0xF) as usize;
                let disp = sext(7, xxx);
                self.asm.ldr_w(R10, CORE, Self::ro(DSP_REG_R0 + n));
                if disp >= 0 {
                    self.asm.add_w_imm(R10, R10, disp as u32);
                } else {
                    self.asm.sub_w_imm(R10, R10, (-disp) as u32);
                }
                self.asm.mov_w_imm(0, 0x00FF_FFFF);
                self.asm.and_w(R10, R10, 0);
                if !read_to_reg {
                    self.src_reg(numreg, R8);
                    if ins.space == DSP_SPACE_X {
                        let ex = self.new_label();
                        self.wr(ins.space, R10, R8, Some(ex));
                        self.deferred.push(Deferred::AfterExit {
                            ex,
                            acc: self.acc,
                            k_done: self.k + 1,
                            next,
                        });
                    } else {
                        self.wr(ins.space, R10, R8, None);
                    }
                } else {
                    self.rd(ins.space, R10, R8);
                    self.write_reg(numreg, R8);
                }
            }
            Kind::MoveXLong => {
                let w = ins.w;
                let read_to_reg = ((w >> 6) & 1) != 0;
                let n = ((w >> 8) & 7) as usize;
                let numreg = (w & 0x3F) as usize;
                self.asm.ldr_w(R10, CORE, Self::ro(DSP_REG_R0 + n));
                self.asm.mov_w_imm(0, ins.w2 & 0x00FF_FFFF);
                self.asm.add_w(R10, R10, 0);
                self.asm.mov_w_imm(0, 0x00FF_FFFF);
                self.asm.and_w(R10, R10, 0);
                if !read_to_reg {
                    self.src_reg(numreg, R8);
                    let ex = self.new_label();
                    self.wr(DSP_SPACE_X, R10, R8, Some(ex));
                    self.deferred.push(Deferred::AfterExit {
                        ex,
                        acc: self.acc,
                        k_done: self.k + 1,
                        next,
                    });
                } else {
                    self.rd(DSP_SPACE_X, R10, R8);
                    self.write_reg(numreg, R8);
                }
            }
            Kind::AluImm => {
                let d = ins.id;
                if ins.iop <= 2 {
                    if ins.isext {
                        self.asm.mov_w_imm(1, ins.ix);
                        self.asm.sbfx_x(1, 1, 0, 24);
                        self.asm.lsl_x_imm(1, 1, 32);
                    } else {
                        self.asm.mov_w_imm(1, ins.ix);
                        self.asm.lsl_x_imm(1, 1, 32);
                    }
                    self.alu_addsub_with_x1(d, ins.iop, ins.live);
                } else {
                    let w = (F_N | F_Z | F_V) & ins.live;
                    let t = self.use_acc(d);
                    self.asm.mov_w_imm(1, ins.ix);
                    self.asm.lsl_x_imm(1, 1, 32);
                    if ins.iop == 4 {
                        self.asm.orr_x(t, t, 1);
                    } else {
                        self.asm.mov_x_imm(2, 0xFF00_0000_FFFF_FFFF);
                        self.asm.orr_x(1, 1, 2);
                        self.asm.and_x(t, t, 1);
                    }
                    self.def_acc(d);
                    if w != 0 {
                        self.asm.mov_w_imm(FLG, 0);
                        self.asm.ubfx_x(0, t, 32, 24);
                        if (w & F_Z) != 0 {
                            self.asm.cmp_w_imm(0, 0);
                            self.asm.cset_w(2, Cc::Eq);
                            self.asm.lsl_w_imm(2, 2, 2);
                            self.asm.orr_w(FLG, FLG, 2);
                        }
                        if (w & F_N) != 0 {
                            self.asm.lsr_w_imm(0, 0, 23);
                            self.asm.lsl_w_imm(0, 0, 3);
                            self.asm.orr_w(FLG, FLG, 0);
                        }
                        self.sr_merge(w);
                    }
                }
            }
            Kind::Fb2 => {
                self.drop_accs();
                let out = self.new_label();
                self.asm.mov_x(0, CTX);
                self.asm.mov_w_imm(1, ins.pc);
                self.asm.mov_w_imm(2, next);
                self.call_fn(h_fallback2 as *const () as usize);
                self.cbz_w(0, out);
                self.deferred.push(Deferred::ExitStub {
                    lbl: out,
                    acc: self.acc,
                    k_done: self.k + 1,
                    pc: None,
                    dyn_exit: true,
                });
            }
            Kind::Movep => {
                let w = ins.w;
                let write_periph = ((w >> 15) & 1) != 0;
                let mode = (w >> 11) & 7;
                let n = ((w >> 8) & 7) as usize;
                let (imm, st) =
                    if ins.preg < 0 { self.ea(mode, n, R10, ins.w2) } else { (false, None) };
                if write_periph {
                    if ins.preg >= 0 {
                        self.src_reg(ins.preg as usize, R8);
                    } else if imm {
                        self.asm.mov_w(R8, R10);
                    } else if let Some(sa) = st {
                        self.rd_static(ins.space, sa, R8);
                    } else {
                        self.rd(ins.space, R10, R8);
                    }
                    self.spill();
                    self.asm.mov_w_imm(1, ins.baddr);
                    self.asm.mov_w(2, R8);
                    if ins.bspace == DSP_SPACE_X {
                        self.asm.mov_x(0, CTX);
                        self.call_fn(h_write_x as *const () as usize);
                        self.unspill();
                        let ex = self.new_label();
                        self.cbnz_w(0, ex);
                        self.deferred.push(Deferred::AfterExit {
                            ex,
                            acc: self.acc,
                            k_done: self.k + 1,
                            next,
                        });
                    } else {
                        self.asm.mov_x(0, CORE);
                        self.call_fn(h_write_y as *const () as usize);
                        self.unspill();
                    }
                } else {
                    self.spill();
                    self.asm.mov_x(0, if ins.bspace == DSP_SPACE_X { CTX } else { CORE });
                    self.asm.mov_w_imm(1, ins.baddr);
                    self.call_fn(if ins.bspace == DSP_SPACE_X {
                        h_read_x as *const () as usize
                    } else {
                        h_read_y as *const () as usize
                    });
                    self.unspill_but(R8);
                    self.asm.mov_w(R8, 0);
                    if ins.preg >= 0 {
                        self.write_reg(ins.preg as usize, R8);
                    } else if let Some(sa) = st {
                        self.wr_static(ins.space, sa, R8);
                    } else {
                        self.wr(ins.space, R10, R8, None);
                    }
                }
            }
            Kind::ShiftImm => {
                let n = ins.ix;
                let d = ins.id;
                let src = usize::from(ins.isext);
                let w = (F_E | F_U | F_N | F_Z | F_V | F_C) & ins.live;
                let s = self.use_acc(src);
                let t = Self::accr(d);
                if w != 0 {
                    self.asm.mov_w_imm(FLG, 0);
                }
                self.asm.mov_x(0, s);
                if ins.iop != 0 {
                    // ASL #n (n in 1..=55)
                    if (w & F_C) != 0 {
                        self.asm.ubfx_x(FLG, 0, 64 - n, 1);
                    }
                    self.asm.asr_x_imm(1, 0, 63 - n);
                    self.asm.add_x_imm(1, 1, 1);
                    self.asm.cmp_x_imm(1, 1);
                    self.asm.cset_w(2, Cc::Hi);
                    if (w & F_V) != 0 {
                        self.asm.lsl_w_imm(1, 2, 1);
                        self.asm.orr_w(FLG, FLG, 1);
                    }
                    self.asm.cmp_w_imm(2, 0);
                    self.set_l_on(Cc::Ne);
                    self.asm.lsl_x_imm(t, 0, n);
                } else {
                    // ASR #n (n in 1..=55)
                    if (w & F_C) != 0 {
                        self.asm.ubfx_x(FLG, 0, n + 7, 1);
                    }
                    self.asm.asr_x_imm(0, 0, 8 + n);
                    self.asm.lsl_x_imm(t, 0, 8);
                }
                self.sm_sat(t, false, w);
                self.def_acc(d);
                self.flags_out(t, w);
            }
            Kind::LuaRel => {
                let w = ins.w;
                let aa = ((w >> 4) & 0xF) + (((w >> 11) & 7) << 4);
                let n = ((w >> 8) & 7) as usize;
                let d = (w & 7) as usize;
                let is_n = ((w >> 3) & 1) != 0;
                let disp = sext(7, aa);
                self.asm.ldr_w(0, CORE, Self::ro(DSP_REG_R0 + n));
                if disp >= 0 {
                    self.asm.add_w_imm(0, 0, disp as u32);
                } else {
                    self.asm.sub_w_imm(0, 0, (-disp) as u32);
                }
                self.asm.mov_w_imm(1, 0x00FF_FFFF);
                self.asm.and_w(0, 0, 1);
                self.asm.str_w(
                    0,
                    CORE,
                    Self::ro(if is_n { DSP_REG_N0 + d } else { DSP_REG_R0 + d }),
                );
                if !is_n {
                    let ex = self.new_label();
                    self.asm.mov_w_imm(1, 0xFFFF);
                    self.asm.cmp_w(0, 1);
                    self.b_cond(Cc::Hi, ex);
                    self.deferred.push(Deferred::AfterExit {
                        ex,
                        acc: self.acc,
                        k_done: self.k + 1,
                        next,
                    });
                }
            }
            Kind::Lua => {
                let w = ins.w;
                let e = (w >> 8) & 0x1F;
                let n = ((w >> 8) & 7) as usize;
                let d = (w & 7) as usize;
                let is_n = ((w >> 3) & 1) != 0;
                self.asm.ldr_w(R8, CORE, Self::ro(DSP_REG_R0 + n));
                let _ = self.ea((e >> 3) & 7, (e & 7) as usize, R10, 0);
                self.asm.ldr_w(R9, CORE, Self::ro(DSP_REG_R0 + n));
                self.asm.str_w(R8, CORE, Self::ro(DSP_REG_R0 + n));
                self.asm.str_w(
                    R9,
                    CORE,
                    Self::ro(if is_n { DSP_REG_N0 + d } else { DSP_REG_R0 + d }),
                );
            }
            Kind::DoImm => {
                let bad = self.new_label();
                let slow = self.new_label();
                let on = self.new_label();
                self.asm.ldr_w(0, CORE, Self::ro(DSP_REG_SP));
                self.asm.mov_w_imm(1, 15);
                self.asm.and_w(1, 0, 1);
                self.asm.cmp_w_imm(1, 13);
                self.b_cond(Cc::Hi, slow);
                self.asm.add_w_imm(0, 0, 2);
                self.asm.str_w(0, CORE, Self::ro(DSP_REG_SP));
                self.asm.add_x_imm(6, CORE, OFF_SSH as u32);
                self.asm.add_x_imm(7, CORE, OFF_SSL as u32);
                self.asm.add_w_imm(5, 1, 1); // rcx + 1
                self.asm.ldrh(2, CORE, Self::ro(DSP_REG_LA));
                self.asm.str_w_idx4(2, 6, 5);
                self.asm.ldrh(2, CORE, Self::ro(DSP_REG_LC));
                self.asm.str_w_idx4(2, 7, 5);
                self.asm.mov_w_imm(2, ins.target);
                self.asm.str_w(2, CORE, Self::ro(DSP_REG_LA));
                self.asm.ldrh(2, CORE, Self::ro(DSP_REG_SR));
                self.asm.add_w_imm(5, 1, 2); // rcx + 2
                self.asm.mov_w_imm(3, next & 0xFFFF);
                self.asm.str_w_idx4(3, 6, 5);
                self.asm.str_w_idx4(2, 7, 5);
                self.asm.str_w(3, CORE, Self::ro(DSP_REG_SSH));
                self.asm.str_w(2, CORE, Self::ro(DSP_REG_SSL));
                self.or_sr_imm(SR_LF);
                self.asm.mov_w_imm(2, ins.count);
                self.asm.str_w(2, CORE, Self::ro(DSP_REG_LC));
                self.bind(on);
                self.deferred.push(Deferred::DoImmSlow {
                    slow,
                    on,
                    bad,
                    la: ins.target,
                    lc: ins.count,
                    next,
                });
                self.deferred.push(Deferred::ExitStub {
                    lbl: bad,
                    acc: self.acc,
                    k_done: self.k + 1,
                    pc: Some(next),
                    dyn_exit: false,
                });
            }
            Kind::LogicSr => {
                let v = ins.ix;
                let (reg_off, val) = if ins.id == 2 {
                    (Self::ro(DSP_REG_OMR), v)
                } else if ins.id == 1 {
                    (Self::ro(DSP_REG_SR), if ins.iop != 0 { v } else { 0xFF00 | v })
                } else {
                    (Self::ro(DSP_REG_SR), if ins.iop != 0 { v << 8 } else { (v << 8) | 0xFF })
                };
                self.asm.ldr_w(0, CORE, reg_off);
                self.asm.mov_w_imm(1, val);
                if ins.iop != 0 {
                    self.asm.orr_w(0, 0, 1);
                } else {
                    self.asm.and_w(0, 0, 1);
                }
                self.asm.str_w(0, CORE, reg_off);
                if ins.term {
                    let keeps_lf = ins.iop != 0 || (v & 0x80) != 0;
                    let la = next.wrapping_sub(1) & 0x00FF_FFFF;
                    let not_la = next == 0 || la > 0xFFFF || self.la_cand[la as usize] == 0;
                    if keeps_lf && not_la && (next as usize) < DSP_PRAM_SIZE {
                        let new_scale = if ins.iop != 0 {
                            (self.mode & 3) | (((v >> 2) & 3) as usize)
                        } else {
                            (self.mode & 3) & (((v >> 2) & 3) as usize)
                        };
                        let new_mode = (self.mode & 4) | new_scale;
                        self.transfer_plain_mode(next, new_mode);
                    } else {
                        self.flush_state(self.acc);
                        self.asm.mov_x(0, CTX);
                        self.asm.mov_w_imm(1, next);
                        self.call_fn(h_next as *const () as usize);
                        let go = self.asm.cbnz_x(0);
                        self.asm.b_far(self.exit_code);
                        let here = self.asm.pos();
                        self.asm.patch(go, here);
                        self.asm.br(0);
                    }
                }
            }
            Kind::Fallback => {
                self.drop_accs();
                self.asm.mov_x(0, CTX);
                self.asm.mov_w_imm(1, ins.pc);
                self.call_fn(h_fallback as *const () as usize);
                self.exit_dyn();
            }
            Kind::Jmp => {
                self.transfer(ins.target);
            }
            Kind::Jsr => {
                let slow = self.new_label();
                let on = self.new_label();
                self.asm.ldr_w(0, CORE, Self::ro(DSP_REG_SP));
                self.asm.mov_w_imm(1, 15);
                self.asm.and_w(1, 0, 1);
                self.asm.cmp_w_imm(1, 15);
                self.b_cond(Cc::Hs, slow);
                self.asm.add_w_imm(0, 0, 1);
                self.asm.str_w(0, CORE, Self::ro(DSP_REG_SP));
                self.asm.ldrh(2, CORE, Self::ro(DSP_REG_SR));
                self.asm.add_x_imm(6, CORE, OFF_SSH as u32);
                self.asm.add_x_imm(7, CORE, OFF_SSL as u32);
                self.asm.add_w_imm(5, 1, 1); // rcx + 1
                self.asm.mov_w_imm(3, next & 0xFFFF);
                self.asm.str_w_idx4(3, 6, 5);
                self.asm.str_w_idx4(2, 7, 5);
                self.asm.str_w(3, CORE, Self::ro(DSP_REG_SSH));
                self.asm.str_w(2, CORE, Self::ro(DSP_REG_SSL));
                self.bind(on);
                self.deferred.push(Deferred::JsrSlow {
                    slow,
                    on,
                    acc: self.acc,
                    next,
                    target: ins.target,
                });
                self.transfer(ins.target);
            }
            Kind::Rts => {
                let st = self.acc;
                let slow = self.new_label();
                let miss = self.new_label();
                let nolf = self.new_label();
                self.asm.ldr_w(0, CORE, Self::ro(DSP_REG_SP));
                self.asm.mov_w_imm(1, 15);
                self.asm.and_w(1, 0, 1);
                self.cbz_w(1, slow);
                self.asm.ldr_w(2, CORE, Self::ro(DSP_REG_SSH)); // w2 = return PC
                self.asm.ldr_w(3, CORE, Self::ro(DSP_REG_SR));
                self.tbz_x(3, 15, nolf); // SR_LF
                self.asm.ldr_w(3, CORE, Self::ro(DSP_REG_LA));
                self.asm.add_w_imm(3, 3, 1);
                self.asm.cmp_w(3, 2);
                self.b_cond(Cc::Eq, slow);
                self.bind(nolf);
                self.asm.sub_w_imm(0, 0, 1);
                self.asm.str_w(0, CORE, Self::ro(DSP_REG_SP));
                self.asm.add_x_imm(6, CORE, OFF_SSH as u32);
                self.asm.add_x_imm(7, CORE, OFF_SSL as u32);
                self.asm.sub_w_imm(5, 1, 1); // rcx - 1
                self.asm.ldr_w_idx4(3, 6, 5);
                self.asm.str_w(3, CORE, Self::ro(DSP_REG_SSH));
                self.asm.ldr_w_idx4(3, 7, 5);
                self.asm.str_w(3, CORE, Self::ro(DSP_REG_SSL));
                self.warm_up();
                self.asm.mov_w_imm(3, DSP_PRAM_SIZE as u32);
                self.asm.cmp_w(2, 3);
                self.b_cond(Cc::Hs, miss);
                self.asm.mov_x_imm(0, self.warm_table[self.mode].as_ptr() as u64);
                self.asm.ldr_x_idx8(0, 0, 2);
                let go = self.asm.cbnz_x(0);
                self.b(miss);
                let here = self.asm.pos();
                self.asm.patch(go, here);
                self.asm.br(0);
                self.deferred.push(Deferred::RtsSlow { slow, miss, acc: st });
            }
            Kind::Jcc => {
                let taken = self.new_label();
                if ins.fuse == 1 {
                    let pv = &block[idx - 1];
                    let t = self.use_acc(ins.fd);
                    if pv.kind == Kind::Pm {
                        self.alu_src(pv.w & 0xFF, ins.fd);
                    } else if pv.isext {
                        self.asm.mov_w_imm(1, pv.ix);
                        self.asm.sbfx_x(1, 1, 0, 24);
                        self.asm.lsl_x_imm(1, 1, 32);
                    } else {
                        self.asm.mov_w_imm(1, pv.ix);
                        self.asm.lsl_x_imm(1, 1, 32);
                    }
                    self.asm.cmp_x(t, 1);
                    self.b_cond(cc_host_a64(ins.cc).expect("fused Jcc has host condition"), taken);
                } else if ins.fuse == 2 {
                    let t = self.use_acc(ins.fd);
                    self.asm.cmp_x_imm(t, 0);
                    self.b_cond(cc_host_a64(ins.cc).expect("fused Jcc has host condition"), taken);
                } else {
                    self.jcc_dsp(ins.cc, taken);
                }
                self.transfer(next);
                self.bind(taken);
                self.transfer(ins.target);
            }
            Kind::BitBr => {
                match ins.bmode {
                    1 => self.rd_static(ins.bspace, ins.baddr, R8),
                    2 => {
                        let mode = (ins.w >> 11) & 7;
                        let n = ((ins.w >> 8) & 7) as usize;
                        let _ = self.ea(mode, n, R10, 0);
                        self.rd(ins.bspace, R10, R8);
                    }
                    _ => self.src_reg(ins.breg, R8),
                }
                let taken = self.new_label();
                if ins.bset {
                    self.tbnz_x(R8, u32::from(ins.bbit), taken);
                } else {
                    self.tbz_x(R8, u32::from(ins.bbit), taken);
                }
                self.transfer(next);
                self.bind(taken);
                self.transfer(ins.target);
            }
        }
    }

    fn emit_deferred(&mut self) {
        let deferred = std::mem::take(&mut self.deferred);
        for d in deferred {
            match d {
                Deferred::ExitStub { lbl, acc, k_done, pc, dyn_exit } => {
                    self.bind(lbl);
                    self.flush_state(acc);
                    let rem = self.n_ins - k_done;
                    if rem > 0 {
                        self.asm.adds_x_imm(BUDGET, BUDGET, rem as u32);
                    }
                    if let Some(target_pc) = pc {
                        self.asm.mov_w_imm(0, target_pc);
                        self.asm.str_w(0, CORE, OFF_PC as u32);
                    }
                    if dyn_exit {
                        self.exit_dyn();
                    } else {
                        self.asm.b_far(self.exit_code);
                    }
                }
                Deferred::SetL { stub, back } => {
                    self.bind(stub);
                    self.or_sr_imm(u32::from(F_L));
                    self.b(back);
                }
                Deferred::UpdateRn { slow, done, n, kind } => {
                    self.bind(slow);
                    self.spill();
                    self.asm.mov_x(0, CORE);
                    self.asm.mov_w_imm(1, n as u32);
                    if kind <= 1 {
                        self.asm.ldr_w(2, CORE, Self::ro(DSP_REG_N0 + n));
                        if kind == 0 {
                            self.asm.neg_w(2, 2);
                        }
                    } else {
                        self.asm.mov_w_imm(2, if kind == 2 { (-1i32) as u32 } else { 1 });
                    }
                    self.call_fn(h_update_rn as *const () as usize);
                    self.unspill();
                    self.b(done);
                }
                Deferred::EaRnn { slow, done, n, dst } => {
                    self.bind(slow);
                    self.spill();
                    self.asm.mov_x(0, CORE);
                    self.asm.mov_w_imm(1, n as u32);
                    self.call_fn(h_ea_rnn as *const () as usize);
                    self.unspill_but(dst);
                    self.asm.mov_w(dst, 0);
                    self.b(done);
                }
                Deferred::RdSlow { slow, done, space, addr, dst } => {
                    self.bind(slow);
                    if space == DSP_SPACE_X {
                        let call = self.new_label();
                        let hi = self.new_label();
                        self.asm.mov_w_imm(1, DSP_MIXBUFFER_BASE);
                        self.asm.sub_w(0, addr, 1);
                        self.asm.cmp_w_imm(0, DSP_MIXBUFFER_SIZE as u32);
                        self.b_cond(Cc::Hs, hi);
                        self.asm.ldr_w_idx4(dst, MIXBUF, 0);
                        self.b(done);
                        self.bind(hi);
                        self.asm.mov_w_imm(1, DSP_MIXBUFFER_ALIAS);
                        self.asm.sub_w(0, addr, 1);
                        self.asm.cmp_w_imm(0, DSP_MIXBUFFER_SIZE as u32);
                        self.b_cond(Cc::Hs, call);
                        self.asm.ldr_w_idx4(dst, MIXBUF, 0);
                        self.b(done);
                        self.bind(call);
                    }
                    self.spill();
                    self.asm.mov_x(0, if space == DSP_SPACE_X { CTX } else { CORE });
                    self.asm.mov_w(1, addr);
                    self.call_fn(if space == DSP_SPACE_X {
                        h_read_x as *const () as usize
                    } else {
                        h_read_y as *const () as usize
                    });
                    self.unspill_but(dst);
                    self.asm.mov_w(dst, 0);
                    self.b(done);
                }
                Deferred::WrSlow { slow, done, space, addr, val, exit_after } => {
                    self.bind(slow);
                    if space == DSP_SPACE_X {
                        let call = self.new_label();
                        let hi = self.new_label();
                        self.asm.mov_w_imm(1, DSP_MIXBUFFER_BASE);
                        self.asm.sub_w(0, addr, 1);
                        self.asm.cmp_w_imm(0, DSP_MIXBUFFER_SIZE as u32);
                        self.b_cond(Cc::Hs, hi);
                        self.asm.str_w_idx4(val, MIXBUF, 0);
                        self.b(done);
                        self.bind(hi);
                        self.asm.mov_w_imm(1, DSP_MIXBUFFER_ALIAS);
                        self.asm.sub_w(0, addr, 1);
                        self.asm.cmp_w_imm(0, DSP_MIXBUFFER_SIZE as u32);
                        self.b_cond(Cc::Hs, call);
                        self.asm.str_w_idx4(val, MIXBUF, 0);
                        self.b(done);
                        self.bind(call);
                        self.spill();
                        self.asm.mov_x(0, CTX);
                        self.asm.mov_w(1, addr);
                        self.asm.mov_w(2, val);
                        self.call_fn(h_write_x as *const () as usize);
                        self.unspill();
                        if let Some(ex) = exit_after {
                            self.cbnz_w(0, ex);
                        }
                        self.b(done);
                    } else {
                        self.spill();
                        self.asm.mov_x(0, CORE);
                        self.asm.mov_w(1, addr);
                        self.asm.mov_w(2, val);
                        self.call_fn(h_write_y as *const () as usize);
                        self.unspill();
                        self.b(done);
                    }
                }
                Deferred::SBit { slow, back, acc_reg, bit } => {
                    self.bind(slow);
                    self.asm.lsl_x_imm(1, acc_reg, 1);
                    self.asm.eor_x(0, acc_reg, 1);
                    self.tbz_x(0, bit, back);
                    self.or_sr_imm(0x80);
                    self.b(back);
                }
                Deferred::Accu24Sat { sat, done, acc_reg, dst, ly } => {
                    self.bind(sat);
                    let neg = self.new_label();
                    self.or_sr_imm(u32::from(F_L));
                    self.tbnz_x(acc_reg, 63, neg);
                    self.asm.mov_w_imm(dst, 0x007F_FFFF);
                    if let Some(lo_reg) = ly {
                        self.asm.mov_w_imm(lo_reg, 0x00FF_FFFF);
                    }
                    self.b(done);
                    self.bind(neg);
                    self.asm.mov_w_imm(dst, 0x0080_0000);
                    if let Some(lo_reg) = ly {
                        self.asm.mov_w_imm(lo_reg, 0);
                    }
                    self.b(done);
                }
                Deferred::SmSat { slow, back, acc_reg, rounded, w } => {
                    self.bind(slow);
                    let neg = self.new_label();
                    let set = self.new_label();
                    self.asm.lsr_x_imm(0, acc_reg, 55);
                    self.asm.lsr_w_imm(1, 0, 6);
                    self.asm.mov_w_imm(2, 4);
                    self.asm.and_w(1, 1, 2);
                    self.asm.mov_w_imm(2, 3);
                    self.asm.and_w(0, 0, 2);
                    self.asm.orr_w(0, 0, 1);
                    self.cbz_w(0, back);
                    self.asm.cmp_w_imm(0, 7);
                    self.b_cond(Cc::Eq, back);
                    self.tbnz_x(acc_reg, 63, neg);
                    self.asm.mov_x_imm(
                        acc_reg,
                        if rounded { 0x007F_FFFF_0000_0000 } else { 0x007F_FFFF_FFFF_FF00 },
                    );
                    self.b(set);
                    self.bind(neg);
                    self.asm.mov_x_imm(acc_reg, 0xFF80_0000_0000_0000);
                    self.bind(set);
                    if (w & F_V) != 0 {
                        self.asm.mov_w_imm(0, u32::from(F_V));
                        self.asm.orr_w(FLG, FLG, 0);
                    }
                    self.or_sr_imm(u32::from(F_L));
                    self.b(back);
                }
                Deferred::DoImmSlow { slow, on, bad, la, lc, next } => {
                    self.bind(slow);
                    self.asm.mov_x(0, CTX);
                    self.asm.mov_w_imm(1, la);
                    self.asm.mov_w_imm(2, lc);
                    self.asm.mov_w_imm(3, next);
                    self.call_fn(h_do as *const () as usize);
                    self.cbnz_w(0, on);
                    self.b(bad);
                }
                Deferred::JsrSlow { slow, on, acc, next, target } => {
                    self.bind(slow);
                    self.asm.mov_x(0, CTX);
                    self.asm.mov_w_imm(1, next);
                    self.call_fn(h_push as *const () as usize);
                    self.cbnz_w(0, on);
                    self.flush_state(acc);
                    self.asm.mov_w_imm(0, target);
                    self.asm.str_w(0, CORE, OFF_PC as u32);
                    self.asm.b_far(self.exit_code);
                }
                Deferred::RtsSlow { slow, miss, acc } => {
                    self.bind(miss);
                    self.acc_store(0);
                    self.acc_store(1);
                    self.asm.str_w(2, CORE, OFF_PC as u32);
                    self.exit_dyn();
                    self.bind(slow);
                    self.flush_state(acc);
                    self.asm.mov_x(0, CTX);
                    self.call_fn(h_rts as *const () as usize);
                    self.exit_dyn();
                }
                Deferred::AfterExit { ex, acc, k_done, next } => {
                    self.bind(ex);
                    self.flush_state(acc);
                    let rem = self.n_ins - k_done;
                    if rem > 0 {
                        self.asm.adds_x_imm(BUDGET, BUDGET, rem as u32);
                    }
                    self.asm.mov_w_imm(0, next);
                    self.asm.str_w(0, CORE, OFF_PC as u32);
                    self.asm.mov_x(0, CTX);
                    self.call_fn(h_loop_check as *const () as usize);
                    self.asm.b_far(self.exit_code);
                }
            }
        }
    }
}

// ---- RecInner Methods ----

impl RecInner {
    fn emit_trampoline(code: &mut CodeMemory, asm: &mut Asm) -> Option<(EnterFn, usize)> {
        let base = code.next() as usize;
        asm.reset(base);
        // enter(x0 = core, x1 = code_ptr, x2 = budget, x3 = ctx) -> x0 = budget_left
        asm.prologue();
        asm.mov_x(CORE, 0);
        asm.mov_x(BUDGET, 2);
        asm.mov_x(CTX, 3);
        asm.mov_x_imm(4, OFF_XRAM as u64);
        asm.add_x(XRAM, CORE, 4);
        asm.mov_x_imm(4, OFF_YRAM as u64);
        asm.add_x(YRAM, CORE, 4);
        asm.mov_x_imm(4, OFF_MIX as u64);
        asm.add_x(MIXBUF, CORE, 4);
        asm.mov_x_imm(4, OFF_EUN as u64);
        asm.add_x(EUN, CTX, 4);
        asm.br(1);

        let exit_word_pos = asm.pos();
        asm.mov_x(0, BUDGET);
        asm.epilogue();

        let entry_ptr = code.push_words(asm.words())?;
        debug_assert_eq!(entry_ptr as usize, base);
        let exit_code = base + 4 * exit_word_pos;
        // SAFETY: `entry_ptr` points to the valid AArch64 `EnterFn` trampoline just pushed.
        let enter: EnterFn = unsafe { std::mem::transmute::<*const u8, EnterFn>(entry_ptr) };
        Some((enter, exit_code))
    }

    pub fn new(pram_gen: u32, pram: &[u32]) -> Option<Self> {
        let _ = tkinds();
        let mut code = match CodeMemory::new(BUF_SIZE) {
            Ok(c) => c,
            Err(e) => {
                log::warn!(
                    target: "apu",
                    "dsp: no executable memory for the AArch64 DSP recompiler ({e}); using interpreter"
                );
                return None;
            }
        };
        let mut asm = Asm::with_capacity(2048);
        let (enter, exit_code) = Self::emit_trampoline(&mut code, &mut asm)?;

        let mut rec = Self {
            code,
            entry: Box::new([[ptr::null(); DSP_PRAM_SIZE]; 8]),
            warm: Box::new([[ptr::null(); DSP_PRAM_SIZE]; 8]),
            la_cand: Box::new([0u8; 0x10000]),
            la_start: Box::new([0u32; 0x10000]),
            gen_id: pram_gen,
            ctx: Ctx::new(),
            enter: Some(enter),
            exit_code,
            broken: false,
            max_block: 64,
            step_mode: false,
            exact_budget: false,
            run_compile_ns: 0,
            fl_seen: vec![0u8; DSP_PRAM_SIZE * 8],
            fl_steps: 0,
            asm_scratch: asm,
        };
        rec.scan(pram);
        Some(rec)
    }

    pub fn is_available(&self) -> bool {
        !self.broken && self.enter.is_some()
    }

    pub(crate) fn set_test_mode(&mut self, max_block: usize, step_mode: bool, exact_budget: bool) {
        self.max_block = max_block;
        self.step_mode = step_mode;
        self.exact_budget = exact_budget;
    }

    pub(crate) fn reset(&mut self, pram_gen: u32, pram: &[u32]) {
        self.code.reset();
        for mode in self.entry.iter_mut() {
            mode.fill(ptr::null());
        }
        for mode in self.warm.iter_mut() {
            mode.fill(ptr::null());
        }
        if let Some((enter, exit_code)) =
            Self::emit_trampoline(&mut self.code, &mut self.asm_scratch)
        {
            self.enter = Some(enter);
            self.exit_code = exit_code;
        } else {
            self.broken = true;
            self.enter = None;
        }
        self.gen_id = pram_gen;
        self.scan(pram);
    }

    fn scan(&mut self, pram: &[u32]) {
        self.la_cand.fill(0);
        self.la_start.fill(0);
        let limit = pram.len().min(DSP_PRAM_SIZE);
        for pc in 0..limit.saturating_sub(1) {
            let w = pram[pc];
            if w >= 0x10_0000 || (w & 0xFF00_0000) != 0 {
                continue;
            }
            let t = tkind_of(w);
            let la = match t {
                TKind::Do | TKind::DoImm => (pram[pc + 1] & 0xFFFF) as usize,
                TKind::Dor | TKind::DorImm => {
                    ((pc as u32).wrapping_add(pram[pc + 1]) & 0xFFFF) as usize
                }
                _ => continue,
            };
            self.la_start[la] = if self.la_cand[la] != 0 { 0 } else { (pc + 2) as u32 };
            self.la_cand[la] = 1;
        }
    }

    fn clean(&self, core: &DspCore, periph: &dyn DspPeriph) -> bool {
        let sr = core.registers[DSP_REG_SR];
        if (sr & SR_GUARD) != 0
            || core.loop_rep != 0
            || core.pc_on_rep != 0
            || core.interrupt_state != DSP_INTERRUPT_NONE
            || core.interrupt_counter != 0
            || periph.dma_running()
            || core.pram_gen != self.gen_id
        {
            return false;
        }
        if (sr & SR_LF) != 0 && self.la_cand[(core.registers[DSP_REG_LA] & 0xFFFF) as usize] == 0 {
            return false;
        }
        for i in 0..8 {
            if core.registers[DSP_REG_R0 + i] > 0xFFFF {
                return false;
            }
        }
        true
    }

    fn flow_edge(&mut self, core: &DspCore, to: u32, written: u8, depth: u32) -> u8 {
        let mut res = self.flow_live(core, to, written, depth);
        let la = to.wrapping_sub(1) & 0x00FF_FFFF;
        if to >= 1 && la <= 0xFFFF && self.la_cand[la as usize] != 0 {
            let start = self.la_start[la as usize];
            if start != 0 && (start as usize) < DSP_PRAM_SIZE {
                res |= self.flow_live(core, start, written, depth);
            } else {
                res |= F_ALL & !written;
            }
        }
        res
    }

    fn flow_live(&mut self, core: &DspCore, mut pc: u32, mut written: u8, depth: u32) -> u8 {
        let all = F_ALL & !written;
        let mut res = 0u8;
        if depth > 24 {
            return all;
        }
        loop {
            if written == F_ALL {
                return res;
            }
            self.fl_steps += 1;
            if (pc as usize) >= DSP_PRAM_SIZE || self.fl_steps > 600 {
                return all;
            }
            let seen_idx = (pc as usize) * 8 + ((written >> 3) as usize);
            let bit = 1u8 << (written & 7);
            if (self.fl_seen[seen_idx] & bit) != 0 {
                return res;
            }
            self.fl_seen[seen_idx] |= bit;

            let ins = decode(core, pc, &self.la_cand, self.step_mode);
            res |= ins.fr & !written;
            if (res | written) == F_ALL {
                return res;
            }
            written |= ins.fw;
            let next = pc.wrapping_add(ins.len);
            if ins.term {
                return match ins.kind {
                    Kind::Jmp => res | self.flow_edge(core, ins.target, written, depth + 1),
                    Kind::Jcc | Kind::BitBr => {
                        res | self.flow_edge(core, next, written, depth + 1)
                            | self.flow_edge(core, ins.target, written, depth + 1)
                    }
                    _ => res | (F_ALL & !written),
                };
            }
            if next >= 1 && next - 1 <= 0xFFFF && self.la_cand[(next - 1) as usize] != 0 {
                return res | self.flow_edge(core, next, written, depth + 1);
            }
            pc = next;
        }
    }

    fn compile(&mut self, core: &DspCore, pc0: u32, mode: usize) -> *const u8 {
        if (pc0 as usize) >= DSP_PRAM_SIZE {
            return ptr::null();
        }
        let existing = self.entry[mode][pc0 as usize];
        if !existing.is_null() {
            return existing;
        }
        let cap = compile_cap_ns();
        if !self.step_mode && !self.exact_budget && cap != 0 && self.run_compile_ns >= cap {
            return ptr::null();
        }
        let t0 = Instant::now();
        if self.code.capacity() - self.code.used() < 64 * 1024 {
            self.reset(core.pram_gen, &core.pram);
            if self.broken {
                return ptr::null();
            }
        }

        let mut v = Vec::with_capacity(self.max_block.min(64));
        let mut pc = pc0;
        let mut ends_at_la = false;
        loop {
            let ins = decode(core, pc, &self.la_cand, self.step_mode);
            let term = ins.term;
            let next = pc.wrapping_add(ins.len);
            v.push(ins);
            if term {
                break;
            }
            if next >= 1 && next - 1 <= 0xFFFF && self.la_cand[(next - 1) as usize] != 0 {
                ends_at_la = true;
                break;
            }
            if v.len() >= self.max_block || (next as usize) >= DSP_PRAM_SIZE {
                break;
            }
            pc = next;
        }

        // Fuse Jcc straight after the op that sets what it reads onto host flags.
        if v.len() >= 2 && v[v.len() - 1].kind == Kind::Jcc && (mode & 4) == 0 && (mode & 3) != 3 {
            let cc = v[v.len() - 1].cc;
            let (fuse, fd) = fuse_of(&v[v.len() - 2], cc);
            if fuse != 0 {
                let j = v.last_mut().expect("v has >= 2 elements");
                j.fuse = fuse;
                j.fd = fd;
                j.fr = 0;
            }
        }

        // Inter-block CCR liveness analysis.
        let mut live = F_ALL;
        if self.max_block > 1 {
            let last = v[v.len() - 1];
            let lnext = last.pc.wrapping_add(last.len);
            self.fl_seen.fill(0);
            self.fl_steps = 0;
            if !last.term {
                live = self.flow_edge(core, lnext, 0, 0);
            } else if last.kind == Kind::Jmp {
                live = self.flow_edge(core, last.target, 0, 0);
            } else if last.kind == Kind::Jcc || last.kind == Kind::BitBr {
                live = self.flow_edge(core, lnext, 0, 0) | self.flow_edge(core, last.target, 0, 0);
            }
        }
        for ins in v.iter_mut().rev() {
            ins.live = live;
            live = (live & !ins.fw) | ins.fr;
        }

        // Check if this block is a pure self-contained DO loop body eligible for an inner copy.
        let last = v[v.len() - 1];
        let lnext = last.pc.wrapping_add(last.len);
        let mut inner_ok = !last.term
            && ends_at_la
            && self.max_block > 1
            && lnext >= 1
            && lnext - 1 <= 0xFFFF
            && self.la_start[(lnext - 1) as usize] == pc0;
        if inner_ok {
            for ins in &v {
                if !matches!(
                    ins.kind,
                    Kind::Pm
                        | Kind::Nop
                        | Kind::AluImm
                        | Kind::ShiftImm
                        | Kind::MoveXyImm
                        | Kind::Lua
                        | Kind::LuaRel
                ) {
                    inner_ok = false;
                    break;
                }
            }
        }

        let base_addr = self.code.next() as usize;
        self.asm_scratch.reset(base_addr);

        let warm_word_off;
        {
            let mut g = Gen::new(
                &mut self.asm_scratch,
                &self.warm,
                &self.la_cand,
                &self.la_start,
                self.exit_code,
                pc0,
                mode,
            );
            g.n_ins = v.len() as i32;
            g.inner_ok = inner_ok;

            // Cold entry loads A and B into x20/x21; warm entry expects them already loaded.
            for i in 0..2 {
                g.acc_load(i);
                g.acc[i] = AccState::Dirty;
            }
            warm_word_off = g.asm.pos();
            g.bind(g.loop_head);

            g.asm.subs_x_imm(BUDGET, BUDGET, g.n_ins as u32);
            g.b_cond(Cc::Lt, g.head_stub);
            g.deferred.push(Deferred::ExitStub {
                lbl: g.head_stub,
                acc: g.acc,
                k_done: 0,
                pc: Some(pc0),
                dyn_exit: false,
            });

            for (i, ins) in v.iter().enumerate() {
                g.k = i as i32;
                g.emit_ins(ins, &v, i);
            }

            if !last.term {
                g.transfer(lnext);
            }

            if g.inner_ok {
                g.bind(g.inner_head);
                g.asm.subs_x_imm(BUDGET, BUDGET, g.n_ins as u32);
                g.b_cond(Cc::Lt, g.head_stub);
                g.acc = [AccState::Dirty, AccState::Dirty];
                for (i, ins) in v.iter().enumerate() {
                    g.k = i as i32;
                    g.emit_ins(ins, &v, i);
                }
                g.warm_up();
                g.asm.ldr_w(0, CORE, Gen::ro(DSP_REG_LC));
                g.asm.sub_w_imm(0, 0, 1);
                g.asm.uxth(0, 0);
                g.asm.str_w(0, CORE, Gen::ro(DSP_REG_LC));
                g.cbnz_w(0, g.inner_head);
                g.b(g.inner_end);
            }

            g.emit_deferred();
        }

        let elapsed = t0.elapsed().as_nanos() as u64;
        self.run_compile_ns = self.run_compile_ns.saturating_add(elapsed);

        let Some(start_ptr) = self.code.push_words(self.asm_scratch.words()) else {
            return ptr::null();
        };
        debug_assert_eq!(start_ptr as usize, base_addr);
        let warm_ptr = start_ptr.wrapping_add(4 * warm_word_off);
        self.entry[mode][pc0 as usize] = start_ptr;
        self.warm[mode][pc0 as usize] = warm_ptr;
        start_ptr
    }

    pub fn run(
        &mut self,
        core: &mut DspCore,
        save_cycles: &mut i32,
        cycles: i32,
        periph: &mut dyn DspPeriph,
    ) -> bool {
        let Some(enter) = self.enter else {
            return false;
        };
        if self.broken {
            return false;
        }
        *save_cycles = save_cycles.saturating_add(cycles);
        if *save_cycles <= 0 {
            return true;
        }
        self.run_compile_ns = 0;
        let mut dma_timer = 0i32;

        while *save_cycles > 0 {
            if core.pram_gen != self.gen_id {
                self.reset(core.pram_gen, &core.pram);
                if self.broken {
                    return false;
                }
            }
            if self.clean(core, periph) && (core.pc as usize) < DSP_PRAM_SIZE {
                let code = self.compile(core, core.pc, mode_of(core));
                if !code.is_null() {
                    let pad = if self.step_mode || self.exact_budget { 1 } else { 64 };
                    let budget = i64::from(*save_cycles / 2) + pad;
                    let mut periph_ptr: *mut dyn DspPeriph = periph;
                    let rec_ptr: *mut RecInner = self;
                    self.ctx.rec = rec_ptr.cast::<()>();
                    self.ctx.core = core;
                    self.ctx.periph_slot = ptr::addr_of_mut!(periph_ptr).cast::<()>();
                    self.ctx.patch_site = ptr::null_mut();
                    self.ctx.native_irq = 0;

                    // SAFETY: `code` is a valid compiled block in `self.code` and `ctx` points to
                    // live `self`, `core`, and `periph_ptr` for this call.
                    let left = unsafe { enter(core, code, budget, &mut self.ctx) };

                    self.ctx.periph_slot = ptr::null_mut();
                    self.ctx.core = ptr::null_mut();

                    let ran = (budget - left).max(0);
                    *save_cycles = save_cycles.saturating_sub((2 * ran) as i32);
                    core.cycle_count = core.cycle_count.wrapping_add(ran as u32);
                    if self.ctx.native_irq != 0 {
                        core.postexecute_interrupts();
                    }
                    if core.is_idle {
                        break;
                    }
                    if ran > 0 {
                        continue;
                    }
                }
            }

            core.execute_instruction(periph);
            *save_cycles -= i32::from(core.instr_cycle);
            core.cycle_count = core.cycle_count.wrapping_add(1);
            periph.tick_dma(&mut dma_timer);
            if core.is_idle {
                break;
            }
        }
        true
    }
}

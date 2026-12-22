//! x86-64 and AArch64 JIT recompiler for the Motorola DSP56300 core.
//!
//! Compiles sequences of DSP56300 instructions into native x86-64 or AArch64 machine code operating directly
//! on [`DspCore`](super::cpu::DspCore), with 56-bit accumulators cached in `r12`/`r13`, dead-flag
//! elimination, lazy CCR evaluation across loops, inline hardware `DO`/`JSR`/`RTS`, and
//! self-patching inter-block chaining. Falls back to the interpreter automatically on unsupported
//! targets, when the `dsp-recompiler` feature is disabled, or when executable memory is
//! unavailable.

use super::cpu::{DspCore, DspPeriph};

/// Returns whether the DSP56300 JIT recompiler is compiled in for this target and feature set.
#[must_use]
pub const fn has_recompiler() -> bool {
    imp::HAS_RECOMPILER
}

/// Returns whether the DSP56300 JIT recompiler is enabled at runtime (`XBASED_DSP_REC != "0"`).
#[must_use]
pub fn rec_enabled() -> bool {
    imp::rec_enabled()
}

/// Per-DSP instance JIT recompiler state (executable code arena, block tables, and context).
pub struct DspRec {
    inner: imp::RecInner,
}

// SAFETY: `DspRec` exclusively owns its executable code arena and block tables,
// and all runtime pointers inside `Ctx` are only populated for the duration of
// an exclusive `&mut self` call to `DspRec::run`. Moving `DspRec` across
// threads is therefore sound.
unsafe impl Send for DspRec {}

impl std::fmt::Debug for DspRec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DspRec")
            .field("has_recompiler", &has_recompiler())
            .field("available", &self.is_available())
            .finish()
    }
}

impl DspRec {
    /// Allocates and initializes a new DSP56300 JIT recompiler instance.
    ///
    /// Returns `None` if the recompiler is not built for this target or executable memory cannot
    /// be allocated.
    #[must_use]
    pub fn new(pram_gen: u32, pram: &[u32]) -> Option<Self> {
        imp::RecInner::new(pram_gen, pram).map(|inner| Self { inner })
    }

    /// Returns true if this instance has a usable executable code arena.
    #[must_use]
    pub fn is_available(&self) -> bool {
        self.inner.is_available()
    }

    /// Executes up to `cycles` DSP cycles via the JIT (falling back to the interpreter when the
    /// core state is not clean for compiled execution).
    ///
    /// Returns `true` if the recompiler handled the run (including interpreter fallbacks), or
    /// `false` if this instance is unavailable and the caller should run the interpreter directly.
    pub fn run(
        &mut self,
        core: &mut DspCore,
        save_cycles: &mut i32,
        cycles: i32,
        periph: &mut dyn DspPeriph,
    ) -> bool {
        self.inner.run(core, save_cycles, cycles, periph)
    }
}

/// Runs the DSP56300 manual instruction suite and random-program differential fuzzer comparing
/// the JIT recompiler against the interpreter.
///
/// Returns `None` when the JIT recompiler is unavailable, `Some(0)` when every manual test and
/// random program matches bit-for-bit, or `Some(n)` with the number of failing checks/programs.
#[must_use]
pub fn rec_selftest(programs: u32, seed: u32) -> Option<u32> {
    imp::rec_selftest(programs, seed)
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android"),
    feature = "dsp-recompiler"
))]
use super::rec_a64 as imp;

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
pub(super) use imp::RecInner;

#[cfg(not(all(
    feature = "dsp-recompiler",
    any(
        all(target_arch = "x86_64", any(unix, windows)),
        all(
            target_arch = "aarch64",
            any(target_os = "macos", target_os = "linux", target_os = "android")
        )
    )
)))]
mod imp {
    use super::{DspCore, DspPeriph};

    pub const HAS_RECOMPILER: bool = false;

    pub fn rec_enabled() -> bool {
        false
    }

    pub struct RecInner;

    impl RecInner {
        pub fn new(_pram_gen: u32, _pram: &[u32]) -> Option<Self> {
            None
        }

        pub fn is_available(&self) -> bool {
            false
        }

        pub fn run(
            &mut self,
            _core: &mut DspCore,
            _save_cycles: &mut i32,
            _cycles: i32,
            _periph: &mut dyn DspPeriph,
        ) -> bool {
            false
        }
    }

    pub fn rec_selftest(_programs: u32, _seed: u32) -> Option<u32> {
        None
    }
}

#[cfg(all(target_arch = "x86_64", any(unix, windows), feature = "dsp-recompiler"))]
mod imp {
    use std::ffi::c_void;
    use std::ptr;
    use std::time::Instant;

    use super::super::cpu::{DspCore, DspPeriph};
    use super::super::emu;
    pub(crate) use super::super::rec_decode::rec_enabled;
    use super::super::rec_decode::{
        Ctx, EnterFn, F_ALL, F_C, F_E, F_L, F_N, F_U, F_V, F_Z, Ins, Kind, OFF_EUN, OFF_MIX,
        OFF_PC, OFF_SSH, OFF_SSL, OFF_XRAM, OFF_YRAM, SR_GUARD, SR_LF, TKind, alu_writes,
        compile_cap_ns, decode, fuse_of, lazy_capable, mode_of, roff, sext, tkind_of, tkinds,
    };
    pub(crate) use super::super::rec_test::rec_selftest;
    use super::super::regs::{
        DSP_INTERRUPT_NONE, DSP_MIXBUFFER_ALIAS, DSP_MIXBUFFER_BASE, DSP_MIXBUFFER_SIZE,
        DSP_PRAM_SIZE, DSP_REG_A, DSP_REG_A0, DSP_REG_A1, DSP_REG_A2, DSP_REG_B, DSP_REG_B0,
        DSP_REG_B1, DSP_REG_B2, DSP_REG_LA, DSP_REG_LC, DSP_REG_LCSAVE, DSP_REG_M0, DSP_REG_N0,
        DSP_REG_OMR, DSP_REG_R0, DSP_REG_SP, DSP_REG_SR, DSP_REG_SSH, DSP_REG_SSL, DSP_REG_X0,
        DSP_REG_X1, DSP_REG_Y0, DSP_REG_Y1, DSP_SPACE_X, DSP_SPACE_Y, DSP_YRAM_SIZE,
        REGISTERS_MASK,
    };
    use super::super::x64::{Asm, Cc, Mem, Reg};

    pub const HAS_RECOMPILER: bool = true;

    #[cfg(unix)]
    unsafe fn alloc_exec(size: usize) -> *mut u8 {
        const PROT_READ: i32 = 1;
        const PROT_WRITE: i32 = 2;
        const PROT_EXEC: i32 = 4;
        const MAP_PRIVATE: i32 = 0x02;
        #[cfg(target_os = "linux")]
        const MAP_ANONYMOUS: i32 = 0x20;
        #[cfg(not(target_os = "linux"))]
        const MAP_ANONYMOUS: i32 = 0x1000;

        unsafe extern "C" {
            fn mmap(
                addr: *mut c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: isize,
            ) -> *mut c_void;
        }

        // SAFETY: Standard anonymous RWX mmap with null address hint and fd -1.
        let p = unsafe {
            mmap(
                ptr::null_mut(),
                size,
                PROT_READ | PROT_WRITE | PROT_EXEC,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p == (usize::MAX as *mut c_void) { ptr::null_mut() } else { p.cast::<u8>() }
    }

    #[cfg(unix)]
    unsafe fn free_exec(p: *mut u8, size: usize) {
        unsafe extern "C" {
            fn munmap(addr: *mut c_void, len: usize) -> i32;
        }
        // SAFETY: `p` was returned by `alloc_exec(size)` and is no longer executed or referenced.
        unsafe {
            let _ = munmap(p.cast::<c_void>(), size);
        }
    }

    #[cfg(windows)]
    unsafe fn alloc_exec(size: usize) -> *mut u8 {
        const MEM_COMMIT_RESERVE: u32 = 0x3000;
        const PAGE_EXECUTE_READWRITE: u32 = 0x40;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualAlloc(
                addr: *mut c_void,
                size: usize,
                fl_allocation_type: u32,
                fl_protect: u32,
            ) -> *mut c_void;
        }

        // SAFETY: Standard anonymous RWX VirtualAlloc request.
        let p = unsafe {
            VirtualAlloc(ptr::null_mut(), size, MEM_COMMIT_RESERVE, PAGE_EXECUTE_READWRITE)
        };
        p.cast::<u8>()
    }

    #[cfg(windows)]
    unsafe fn free_exec(p: *mut u8, _size: usize) {
        const MEM_RELEASE: u32 = 0x8000;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualFree(addr: *mut c_void, size: usize, dw_free_type: u32) -> i32;
        }

        // SAFETY: `p` was returned by `alloc_exec` and is no longer executed or referenced.
        unsafe {
            let _ = VirtualFree(p.cast::<c_void>(), 0, MEM_RELEASE);
        }
    }

    // ---- Calling Convention Registers ----

    #[cfg(not(windows))]
    const ARG0: Reg = Reg::Rdi;
    #[cfg(not(windows))]
    const ARG1: Reg = Reg::Rsi;
    #[cfg(not(windows))]
    const ARG2: Reg = Reg::Rdx;
    #[cfg(not(windows))]
    const ARG3: Reg = Reg::Rcx;

    #[cfg(windows)]
    const ARG0: Reg = Reg::Rcx;
    #[cfg(windows)]
    const ARG1: Reg = Reg::Rdx;
    #[cfg(windows)]
    const ARG2: Reg = Reg::R8;
    #[cfg(windows)]
    const ARG3: Reg = Reg::R9;

    // ---- DSP Flag & Offset Constants ----

    #[inline]
    const fn rg(idx: usize) -> Mem {
        Mem::disp(Reg::Rbx, roff(idx))
    }

    #[inline]
    const fn slot(i: i32) -> Mem {
        Mem::disp(Reg::Rsp, 32 + 8 * i)
    }

    const fn cc_host(cc: u32) -> Option<Cc> {
        match cc {
            0 => Some(Cc::Ae),
            8 => Some(Cc::B),
            1 => Some(Cc::Ge),
            9 => Some(Cc::L),
            2 => Some(Cc::Ne),
            10 => Some(Cc::E),
            3 => Some(Cc::Ns),
            11 => Some(Cc::S),
            7 => Some(Cc::G),
            15 => Some(Cc::Le),
            _ => None,
        }
    }

    const BUF_SIZE: usize = 8 << 20;

    pub struct RecInner {
        buf: *mut u8,
        used: usize,
        size: usize,
        /// Heap-allocated cold entry table (mode 0..8, pc 0..4096).
        entry: Box<[[*mut u8; DSP_PRAM_SIZE]; 8]>,
        /// Heap-allocated warm entry table (stable address baked into JIT `RTS`).
        warm: Box<[[*mut u8; DSP_PRAM_SIZE]; 8]>,
        /// Heap-allocated `LA` candidate table (stable address baked into JIT `loop_end`).
        la_cand: Box<[u8; 0x10000]>,
        /// Loop start PC for each unique `LA` (`0` if none or multiple `DO`s share `LA`).
        la_start: Box<[u32; 0x10000]>,
        gen_id: u32,
        ctx: Ctx,
        enter: Option<EnterFn>,
        exit_code: usize,
        code_base: usize,
        broken: bool,
        max_block: usize,
        step_mode: bool,
        exact_budget: bool,
        run_compile_ns: u64,
        fl_seen: Vec<u8>,
        fl_steps: u32,
        asm_scratch: Asm,
    }

    impl Drop for RecInner {
        fn drop(&mut self) {
            if !self.buf.is_null() {
                // SAFETY: `self.buf` was allocated by `alloc_exec(self.size)`.
                unsafe {
                    free_exec(self.buf, self.size);
                }
                self.buf = ptr::null_mut();
            }
        }
    }

    // ---- Extern "C" Runtime Helpers Called by JIT Code ----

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

    unsafe extern "C" fn h_write_x(ctx: *mut Ctx, addr: u32, val: u32) -> u8 {
        // SAFETY: `ctx`, `rec`, `core`, and `periph_slot` are valid during `RecInner::run`.
        unsafe {
            let core = &mut *(*ctx).core;
            let periph = Ctx::periph_from_slot((*ctx).periph_slot);
            core.write_memory(DSP_SPACE_X, addr & 0x00FF_FFFF, val, periph);
            let rec = &*((*ctx).rec.cast::<RecInner>());
            // A peripheral write can only make the core leave the JIT by halting
            // (`is_idle`), modifying P-RAM (`pram_gen`), or leaving DMA running.
            u8::from(core.is_idle || core.pram_gen != rec.gen_id || periph.dma_running())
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

    unsafe extern "C" fn h_fallback2(ctx: *mut Ctx, pc: u32, next: u32) -> u8 {
        // SAFETY: `ctx`, `rec`, `core`, and `periph_slot` are valid during `RecInner::run`.
        unsafe {
            let core = &mut *(*ctx).core;
            let periph = Ctx::periph_from_slot((*ctx).periph_slot);
            core.pc = pc;
            core.execute_instruction(periph);
            let rec = &*((*ctx).rec.cast::<RecInner>());
            u8::from(core.pc == next && !core.is_idle && rec.clean(core, periph))
        }
    }

    unsafe extern "C" fn h_push(ctx: *mut Ctx, ret: u32) -> u8 {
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

    unsafe extern "C" fn h_loop_end(ctx: *mut Ctx, mode: i32) -> u8 {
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
            u8::from(rec.clean(core, periph) && mode_of(core) == (mode as usize))
        }
    }

    unsafe fn lookup_code(ctx: *mut Ctx) -> *mut u8 {
        // SAFETY: `ctx`, `rec`, `core`, and `periph_slot` are valid during `RecInner::run`.
        unsafe {
            let core = &*(*ctx).core;
            let periph = Ctx::periph_from_slot((*ctx).periph_slot);
            let rec = &mut *((*ctx).rec.cast::<RecInner>());
            if core.is_idle || (core.pc as usize) >= DSP_PRAM_SIZE || !rec.clean(core, periph) {
                return ptr::null_mut();
            }
            let sc = mode_of(core);
            let mut e = rec.entry[sc][core.pc as usize];
            if e.is_null() && rec.size - rec.used >= 256 * 1024 {
                e = rec.compile(core, core.pc, sc);
            }
            e
        }
    }

    unsafe extern "C" fn h_lookup(ctx: *mut Ctx) -> *mut u8 {
        // SAFETY: Forwarded from JIT while `RecInner::run` is active.
        unsafe { lookup_code(ctx) }
    }

    unsafe extern "C" fn h_link(ctx: *mut Ctx, site: *mut u8) -> *mut u8 {
        // SAFETY: `ctx` is valid during `RecInner::run`; `site` points to a 5-byte `jmp rel32` in our RWX arena.
        unsafe {
            let e = lookup_code(ctx);
            if !e.is_null() && !site.is_null() {
                let x = &*ctx;
                let core = &*x.core;
                let rec = &*(x.rec.cast::<RecInner>());
                let w = rec.warm[mode_of(core)][core.pc as usize];
                if !w.is_null() {
                    let rel = (w as isize) - ((site as isize) + 5);
                    if let Ok(rel32) = i32::try_from(rel) {
                        ptr::copy_nonoverlapping(rel32.to_le_bytes().as_ptr(), site.add(1), 4);
                    }
                }
            }
            e
        }
    }

    unsafe extern "C" fn h_do(ctx: *mut Ctx, la: u32, lc: u32, ret: u32) -> u8 {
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

    unsafe extern "C" fn h_next(ctx: *mut Ctx, next: u32) -> *mut u8 {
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

    // ---- Code Generator ----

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
            check_lazy: bool,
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
            dst: Reg,
        },
        RdSlow {
            slow: LabelId,
            done: LabelId,
            space: u32,
            addr: Reg,
            dst: Reg,
        },
        WrSlow {
            slow: LabelId,
            done: LabelId,
            space: u32,
            addr: Reg,
            val: Reg,
            exit_after: Option<LabelId>,
        },
        SBit {
            slow: LabelId,
            back: LabelId,
            acc_reg: Reg,
            bit: u8,
        },
        Accu24Sat {
            sat: LabelId,
            done: LabelId,
            acc_reg: Reg,
            dst: Reg,
            ly: Option<Reg>,
        },
        SmSat {
            slow: LabelId,
            back: LabelId,
            acc_reg: Reg,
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
        warm_table: &'a [[*mut u8; DSP_PRAM_SIZE]; 8],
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
        lazy_k: i32,
        lazy_pending: bool,
        lazy_mask: u8,
        lazy_form: u8,
        k: i32,
    }

    impl<'a> Gen<'a> {
        fn new(
            asm: &'a mut Asm,
            warm_table: &'a [[*mut u8; DSP_PRAM_SIZE]; 8],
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
                lazy_k: -1,
                lazy_pending: false,
                lazy_mask: 0,
                lazy_form: 0,
                k: 0,
            }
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
            for disp_off in fixes {
                self.asm.patch_rel32_local(disp_off, pos);
            }
        }

        fn jcc(&mut self, cc: Cc, id: LabelId) {
            if let Some(pos) = self.labels[id.0].pos {
                self.asm.jcc_local(cc, pos);
            } else {
                let disp_off = self.asm.jcc_rel32_placeholder(cc);
                self.labels[id.0].fix.push(disp_off);
            }
        }

        fn jmp(&mut self, id: LabelId) {
            if let Some(pos) = self.labels[id.0].pos {
                let disp_off = self.asm.jmp_rel32_placeholder();
                self.asm.patch_rel32_local(disp_off, pos);
            } else {
                let disp_off = self.asm.jmp_rel32_placeholder();
                self.labels[id.0].fix.push(disp_off);
            }
        }

        fn call_fn(&mut self, addr: usize) {
            self.asm.mov_ri64(Reg::Rax, addr as u64);
            self.asm.call_r64(Reg::Rax);
        }

        fn spill(&mut self) {
            self.asm.mov_mr32(slot(0), Reg::R8);
            self.asm.mov_mr32(slot(1), Reg::R9);
            self.asm.mov_mr32(slot(2), Reg::R10);
            self.asm.mov_mr32(slot(3), Reg::R11);
        }

        fn unspill(&mut self) {
            self.asm.mov_rm32(Reg::R8, slot(0));
            self.asm.mov_rm32(Reg::R9, slot(1));
            self.asm.mov_rm32(Reg::R10, slot(2));
            self.asm.mov_rm32(Reg::R11, slot(3));
        }

        fn unspill_but(&mut self, keep: Reg) {
            if keep != Reg::R8 {
                self.asm.mov_rm32(Reg::R8, slot(0));
            }
            if keep != Reg::R9 {
                self.asm.mov_rm32(Reg::R9, slot(1));
            }
            if keep != Reg::R10 {
                self.asm.mov_rm32(Reg::R10, slot(2));
            }
            if keep != Reg::R11 {
                self.asm.mov_rm32(Reg::R11, slot(3));
            }
        }

        #[inline]
        const fn accr(i: usize) -> Reg {
            if i != 0 { Reg::R13 } else { Reg::R12 }
        }

        fn acc_load(&mut self, i: usize) {
            let t = Self::accr(i);
            self.asm.mov_rm32(t, rg(DSP_REG_A1 + i));
            self.asm.shl_ri64(t, 32);
            self.asm.mov_rm32(Reg::Rax, rg(DSP_REG_A2 + i));
            self.asm.shl_ri64(Reg::Rax, 56);
            self.asm.or_rr64(t, Reg::Rax);
            self.asm.mov_rm32(Reg::Rax, rg(DSP_REG_A0 + i));
            self.asm.shl_ri64(Reg::Rax, 8);
            self.asm.or_rr64(t, Reg::Rax);
        }

        fn acc_store(&mut self, i: usize) {
            let t = Self::accr(i);
            self.asm.mov_rr64(Reg::Rax, t);
            self.asm.shr_ri64(Reg::Rax, 8);
            self.asm.and_ri32(Reg::Rax, 0x00FF_FFFF);
            self.asm.mov_mr32(rg(DSP_REG_A0 + i), Reg::Rax);
            self.asm.mov_rr64(Reg::Rax, t);
            self.asm.shr_ri64(Reg::Rax, 32);
            self.asm.and_ri32(Reg::Rax, 0x00FF_FFFF);
            self.asm.mov_mr32(rg(DSP_REG_A1 + i), Reg::Rax);
            self.asm.mov_rr64(Reg::Rax, t);
            self.asm.shr_ri64(Reg::Rax, 56);
            self.asm.mov_mr32(rg(DSP_REG_A2 + i), Reg::Rax);
        }

        fn use_acc(&mut self, i: usize) -> Reg {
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
            self.asm.mov_rr64(ARG0, Reg::R15);
            self.call_fn(h_lookup as *const () as usize);
            self.asm.test_rr64(Reg::Rax, Reg::Rax);
            self.asm.jcc_abs(Cc::E, self.exit_code);
            self.asm.jmp_r64(Reg::Rax);
        }

        fn set_l_on(&mut self, cc: Cc) {
            let stub = self.new_label();
            let back = self.new_label();
            self.jcc(cc, stub);
            self.bind(back);
            self.deferred.push(Deferred::SetL { stub, back });
        }

        fn update_rn(&mut self, n: usize, kind: u8, cur: Option<Reg>) {
            let slow = self.new_label();
            let done = self.new_label();
            self.asm.cmp_mi16(Mem::disp(Reg::Rbx, roff(DSP_REG_M0 + n)), -1);
            self.jcc(Cc::Ne, slow);
            if let Some(c) = cur {
                match kind {
                    2 => self.asm.lea(Reg::Rax, Mem::disp(c, -1)),
                    3 => self.asm.lea(Reg::Rax, Mem::disp(c, 1)),
                    _ => self.asm.mov_rr32(Reg::Rax, c),
                }
            } else {
                self.asm.mov_rm32(Reg::Rax, rg(DSP_REG_R0 + n));
                if kind == 2 {
                    self.asm.dec_r32(Reg::Rax);
                }
                if kind == 3 {
                    self.asm.inc_r32(Reg::Rax);
                }
            }
            if kind == 0 {
                self.asm.sub_rm32(Reg::Rax, rg(DSP_REG_N0 + n));
            }
            if kind == 1 {
                self.asm.add_rm32(Reg::Rax, rg(DSP_REG_N0 + n));
            }
            self.asm.movzx_r32_r16(Reg::Rax, Reg::Rax);
            self.asm.mov_mr32(rg(DSP_REG_R0 + n), Reg::Rax);
            self.bind(done);
            self.deferred.push(Deferred::UpdateRn { slow, done, n, kind });
        }

        /// Computes effective address into `dst`, returning `(is_immediate, static_addr)`.
        fn ea(&mut self, mode: u32, n: usize, dst: Reg, w2: u32) -> (bool, Option<u32>) {
            match mode {
                0..=3 => {
                    self.asm.mov_rm32(dst, rg(DSP_REG_R0 + n));
                    self.update_rn(n, mode as u8, Some(dst));
                    (false, None)
                }
                4 => {
                    self.asm.mov_rm32(dst, rg(DSP_REG_R0 + n));
                    (false, None)
                }
                5 => {
                    let slow = self.new_label();
                    let done = self.new_label();
                    self.asm.movzx_r32_m16(Reg::Rax, Mem::disp(Reg::Rbx, roff(DSP_REG_M0 + n)));
                    self.asm.cmp_ri32(Reg::Rax, 0xFFFF);
                    self.jcc(Cc::Ne, slow);
                    self.asm.mov_rm32(dst, rg(DSP_REG_R0 + n));
                    self.asm.add_rm32(dst, rg(DSP_REG_N0 + n));
                    self.asm.and_ri32(dst, 0xFFFF);
                    self.bind(done);
                    self.deferred.push(Deferred::EaRnn { slow, done, n, dst });
                    (false, None)
                }
                6 => {
                    let sa = w2 & 0x00FF_FFFF;
                    self.asm.mov_ri32(dst, sa);
                    (n != 0, Some(sa))
                }
                _ => {
                    self.update_rn(n, 2, None);
                    self.asm.mov_rm32(dst, rg(DSP_REG_R0 + n));
                    (false, None)
                }
            }
        }

        fn rd(&mut self, space: u32, addr: Reg, dst: Reg) {
            let slow = self.new_label();
            let done = self.new_label();
            if space == DSP_SPACE_X {
                self.asm.cmp_ri32(addr, DSP_MIXBUFFER_ALIAS as i32);
                self.jcc(Cc::Ae, slow);
                self.asm.mov_rm32(dst, Mem::sib(Reg::Rbx, addr, 4, OFF_XRAM));
            } else {
                self.asm.cmp_ri32(addr, DSP_YRAM_SIZE as i32);
                self.jcc(Cc::Ae, slow);
                self.asm.mov_rm32(dst, Mem::sib(Reg::Rbx, addr, 4, OFF_YRAM));
            }
            self.bind(done);
            self.deferred.push(Deferred::RdSlow { slow, done, space, addr, dst });
        }

        fn wr(&mut self, space: u32, addr: Reg, val: Reg, exit_after: Option<LabelId>) {
            let slow = self.new_label();
            let done = self.new_label();
            if space == DSP_SPACE_X {
                self.asm.cmp_ri32(addr, DSP_MIXBUFFER_ALIAS as i32);
                self.jcc(Cc::Ae, slow);
                self.asm.mov_mr32(Mem::sib(Reg::Rbx, addr, 4, OFF_XRAM), val);
            } else {
                self.asm.cmp_ri32(addr, DSP_YRAM_SIZE as i32);
                self.jcc(Cc::Ae, slow);
                self.asm.mov_mr32(Mem::sib(Reg::Rbx, addr, 4, OFF_YRAM), val);
            }
            self.bind(done);
            self.deferred.push(Deferred::WrSlow { slow, done, space, addr, val, exit_after });
        }

        fn rd_static(&mut self, space: u32, addr: u32, dst: Reg) {
            if space == DSP_SPACE_X && addr < DSP_MIXBUFFER_ALIAS {
                self.asm.mov_rm32(dst, Mem::disp(Reg::Rbx, OFF_XRAM + 4 * addr as i32));
            } else if space == DSP_SPACE_X
                && (DSP_MIXBUFFER_BASE..DSP_MIXBUFFER_BASE + DSP_MIXBUFFER_SIZE as u32)
                    .contains(&addr)
            {
                self.asm.mov_rm32(
                    dst,
                    Mem::disp(Reg::Rbx, OFF_MIX + 4 * (addr - DSP_MIXBUFFER_BASE) as i32),
                );
            } else if space == DSP_SPACE_X
                && (DSP_MIXBUFFER_ALIAS..DSP_MIXBUFFER_ALIAS + DSP_MIXBUFFER_SIZE as u32)
                    .contains(&addr)
            {
                self.asm.mov_rm32(
                    dst,
                    Mem::disp(Reg::Rbx, OFF_MIX + 4 * (addr - DSP_MIXBUFFER_ALIAS) as i32),
                );
            } else if space == DSP_SPACE_Y && (addr as usize) < DSP_YRAM_SIZE {
                self.asm.mov_rm32(dst, Mem::disp(Reg::Rbx, OFF_YRAM + 4 * addr as i32));
            } else {
                self.spill();
                self.asm.mov_rr64(ARG0, if space == DSP_SPACE_X { Reg::R15 } else { Reg::Rbx });
                self.asm.mov_ri32(ARG1, addr);
                self.call_fn(if space == DSP_SPACE_X {
                    h_read_x as *const () as usize
                } else {
                    h_read_y as *const () as usize
                });
                self.unspill_but(dst);
                self.asm.mov_rr32(dst, Reg::Rax);
            }
        }

        fn wr_static(&mut self, space: u32, addr: u32, val: Reg) {
            if space == DSP_SPACE_X && addr < DSP_MIXBUFFER_ALIAS {
                self.asm.mov_mr32(Mem::disp(Reg::Rbx, OFF_XRAM + 4 * addr as i32), val);
            } else if space == DSP_SPACE_X
                && (DSP_MIXBUFFER_BASE..DSP_MIXBUFFER_BASE + DSP_MIXBUFFER_SIZE as u32)
                    .contains(&addr)
            {
                self.asm.mov_mr32(
                    Mem::disp(Reg::Rbx, OFF_MIX + 4 * (addr - DSP_MIXBUFFER_BASE) as i32),
                    val,
                );
            } else if space == DSP_SPACE_X
                && (DSP_MIXBUFFER_ALIAS..DSP_MIXBUFFER_ALIAS + DSP_MIXBUFFER_SIZE as u32)
                    .contains(&addr)
            {
                self.asm.mov_mr32(
                    Mem::disp(Reg::Rbx, OFF_MIX + 4 * (addr - DSP_MIXBUFFER_ALIAS) as i32),
                    val,
                );
            } else if space == DSP_SPACE_Y && (addr as usize) < DSP_YRAM_SIZE {
                self.asm.mov_mr32(Mem::disp(Reg::Rbx, OFF_YRAM + 4 * addr as i32), val);
            } else {
                self.spill();
                self.asm.mov_ri32(ARG1, addr);
                self.asm.mov_rr32(ARG2, val);
                if space == DSP_SPACE_X {
                    self.asm.mov_rr64(ARG0, Reg::R15);
                    self.call_fn(h_write_x as *const () as usize);
                } else {
                    self.asm.mov_rr64(ARG0, Reg::Rbx);
                    self.call_fn(h_write_y as *const () as usize);
                }
                self.unspill();
            }
        }

        fn s_bit(&mut self, acc_reg: Reg) {
            if self.scale == 3 {
                return;
            }
            let bit: u8 = if self.scale == 1 {
                55
            } else if self.scale == 2 {
                53
            } else {
                54
            };
            let slow = self.new_label();
            let back = self.new_label();
            self.asm.test_mi32(rg(DSP_REG_SR), 0x80);
            self.jcc(Cc::E, slow);
            self.bind(back);
            self.deferred.push(Deferred::SBit { slow, back, acc_reg, bit });
        }

        fn accu24(&mut self, i: usize, dst: Reg, ly: Option<Reg>) {
            let t = self.use_acc(i);
            let sat = self.new_label();
            let done = self.new_label();
            self.s_bit(t);
            let sh: u8 = if self.scale == 1 {
                33
            } else if self.scale == 2 {
                31
            } else {
                32
            };
            self.asm.mov_rr64(Reg::Rax, t);
            if self.scale == 2 {
                self.asm.mov_rr64(Reg::Rdx, t);
                self.asm.shl_ri64(Reg::Rdx, 1);
                self.asm.mov_ri64(Reg::Rcx, 1u64 << 55);
                self.asm.and_rr64(Reg::Rdx, Reg::Rcx);
                self.asm.btr_ri64(Reg::Rax, 55);
                self.asm.or_rr64(Reg::Rax, Reg::Rdx);
                self.asm.sar_ri64(Reg::Rax, 54);
            } else {
                self.asm.sar_ri64(Reg::Rax, if self.scale == 1 { 56 } else { 55 });
            }
            self.asm.add_ri64(Reg::Rax, 1);
            self.asm.cmp_ri64(Reg::Rax, 1);
            self.jcc(Cc::A, sat);
            self.asm.mov_rr64(dst, t);
            self.asm.shr_ri64(dst, sh);
            self.asm.and_ri32(dst, 0x00FF_FFFF);
            if let Some(lo_reg) = ly {
                self.asm.mov_rr64(lo_reg, t);
                self.asm.shr_ri64(
                    lo_reg,
                    if self.scale == 1 {
                        9
                    } else if self.scale == 2 {
                        7
                    } else {
                        8
                    },
                );
                self.asm.and_ri32(lo_reg, 0x00FF_FFFF);
            }
            self.bind(done);
            self.deferred.push(Deferred::Accu24Sat { sat, done, acc_reg: t, dst, ly });
        }

        fn acc_from24(&mut self, i: usize, v: Reg) {
            let t = Self::accr(i);
            self.asm.mov_rr32(Reg::Rax, v);
            self.asm.shl_ri32(Reg::Rax, 8);
            self.asm.movsxd(t, Reg::Rax);
            self.asm.shl_ri64(t, 24);
            self.def_acc(i);
        }

        const fn is_accpart(reg: usize) -> bool {
            matches!(
                reg,
                DSP_REG_A0 | DSP_REG_A1 | DSP_REG_A2 | DSP_REG_B0 | DSP_REG_B1 | DSP_REG_B2
            )
        }

        const fn accpart_of(reg: usize) -> usize {
            if matches!(reg, DSP_REG_B0 | DSP_REG_B1 | DSP_REG_B2) { 1 } else { 0 }
        }

        fn src_reg(&mut self, reg: usize, dst: Reg) {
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
            self.asm.mov_rm32(dst, rg(reg));
        }

        fn dst_reg(&mut self, reg: usize, v: Reg, masked: bool) {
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
                    self.asm.mov_mi32(rg(reg), 0);
                    return;
                }
                if m < 32 {
                    self.asm.and_ri32(v, ((1u32 << m) - 1) as i32);
                    self.asm.mov_mr32(rg(reg), v);
                    return;
                }
            }
            self.asm.mov_mr32(rg(reg), v);
        }

        fn s24(&mut self, dst: Reg, reg: usize) {
            self.asm.mov_rm32(dst, rg(reg));
            self.asm.shl_ri32(dst, 8);
            self.asm.movsxd(dst, dst);
        }

        fn eunz(&mut self, t: Reg, want: u8) {
            if self.scale == 3 {
                return;
            }
            if (want & (F_E | F_U | F_N)) == (F_E | F_U | F_N) || (want & (F_E | F_U)) != 0 {
                if (want & F_Z) != 0 {
                    self.asm.test_rr64(t, t);
                    self.asm.setcc(Cc::E, Reg::Rdx);
                    self.asm.movzx_r32_r8(Reg::Rdx, Reg::Rdx);
                    self.asm.lea(Reg::Rsi, Mem::sib(Reg::Rsi, Reg::Rdx, 4, 0));
                }
                self.asm.mov_rr64(Reg::Rax, t);
                self.asm.shr_ri64(Reg::Rax, 53);
                self.asm.movzx_r32_m8(
                    Reg::Rax,
                    Mem::sib(Reg::R15, Reg::Rax, 1, OFF_EUN + (2048 * self.scale) as i32),
                );
                if (want & (F_E | F_U | F_N)) != (F_E | F_U | F_N) {
                    self.asm.and_ri32(Reg::Rax, i32::from(want & (F_E | F_U | F_N)));
                }
                self.asm.or_rr32(Reg::Rsi, Reg::Rax);
                return;
            }
            let e_lo: u8 = if self.scale == 1 {
                56
            } else if self.scale == 2 {
                54
            } else {
                55
            };
            if (want & (F_Z | F_N)) != 0 {
                self.asm.test_rr64(t, t);
                if (want & F_Z) != 0 {
                    self.asm.setcc(Cc::E, Reg::Rax);
                    self.asm.movzx_r32_r8(Reg::Rax, Reg::Rax);
                    self.asm.lea(Reg::Rsi, Mem::sib(Reg::Rsi, Reg::Rax, 4, 0));
                }
                if (want & F_N) != 0 {
                    self.asm.setcc(Cc::S, Reg::Rax);
                    self.asm.movzx_r32_r8(Reg::Rax, Reg::Rax);
                    self.asm.lea(Reg::Rsi, Mem::sib(Reg::Rsi, Reg::Rax, 8, 0));
                }
            }
            if (want & F_E) != 0 {
                self.asm.mov_rr64(Reg::Rax, t);
                self.asm.sar_ri64(Reg::Rax, e_lo);
                self.asm.add_ri64(Reg::Rax, 1);
                self.asm.cmp_ri64(Reg::Rax, 1);
                self.asm.setcc(Cc::A, Reg::Rax);
                self.asm.movzx_r32_r8(Reg::Rax, Reg::Rax);
                self.asm.shl_ri32(Reg::Rax, 5);
                self.asm.or_rr32(Reg::Rsi, Reg::Rax);
            }
            if (want & F_U) != 0 {
                self.asm.mov_rr64(Reg::Rax, t);
                self.asm.shl_ri64(Reg::Rax, 63 - e_lo);
                self.asm.mov_rr64(Reg::Rdx, Reg::Rax);
                self.asm.add_rr64(Reg::Rdx, Reg::Rdx);
                self.asm.xor_rr64(Reg::Rax, Reg::Rdx);
                self.asm.setcc(Cc::Ns, Reg::Rax);
                self.asm.movzx_r32_r8(Reg::Rax, Reg::Rax);
                self.asm.shl_ri32(Reg::Rax, 4);
                self.asm.or_rr32(Reg::Rsi, Reg::Rax);
            }
        }

        fn lazy_ops(&self) -> bool {
            self.k == self.lazy_k && !self.sm
        }

        fn lazy_mark(&mut self, form: u8, w: u8) {
            self.asm.mov_mi32(slot(5), 0x8000_0000);
            self.lazy_pending = true;
            self.lazy_mask = w;
            self.lazy_form = form;
        }

        fn flags_out(&mut self, res: Reg, w: u8, res_only: bool) {
            if res_only && self.lazy_ops() {
                self.asm.mov_rr64(Reg::Rbp, res);
                self.lazy_mark(1, w);
                return;
            }
            if self.k == self.lazy_k {
                self.asm.mov_rr64(Reg::Rbp, res);
                self.asm.or_ri32(Reg::Rsi, 0x8000_0000u32 as i32);
                self.asm.mov_mr32(slot(5), Reg::Rsi);
                self.lazy_pending = true;
                self.lazy_mask = w;
                return;
            }
            self.eunz(res, w);
            self.sr_merge(w);
        }

        fn materialize(&mut self) {
            if self.lazy_form == 0 {
                self.asm.mov_rm32(Reg::Rsi, slot(5));
                self.asm.and_ri32(Reg::Rsi, 0x7FFF_FFFF);
            } else {
                self.asm.xor_rr32(Reg::Rsi, Reg::Rsi);
                if self.lazy_form >= 2 {
                    if self.lazy_form == 2 {
                        self.asm.add_rm64(Reg::Rbp, slot(6));
                    } else {
                        self.asm.sub_rm64(Reg::Rbp, slot(6));
                    }
                    if (self.lazy_mask & F_C) != 0 {
                        self.asm.setcc(Cc::B, Reg::Rsi);
                    }
                    if (self.lazy_mask & F_V) != 0 {
                        self.asm.setcc(Cc::O, Reg::Rax);
                        self.asm.movzx_r32_r8(Reg::Rax, Reg::Rax);
                        self.asm.lea(Reg::Rsi, Mem::sib(Reg::Rsi, Reg::Rax, 2, 0));
                    }
                }
            }
            self.eunz(Reg::Rbp, self.lazy_mask & (F_E | F_U | F_N | F_Z));
            self.sr_merge(self.lazy_mask);
            self.asm.mov_mi32(slot(5), 0);
        }

        fn sr_merge(&mut self, mask: u8) {
            if mask == 0 {
                return;
            }
            self.asm.mov_rm32(Reg::Rdx, rg(DSP_REG_SR));
            self.asm.and_ri32(Reg::Rdx, !(u32::from(mask)) as i32);
            self.asm.or_rr32(Reg::Rdx, Reg::Rsi);
            self.asm.mov_mr32(rg(DSP_REG_SR), Reg::Rdx);
        }

        fn rnd(&mut self, t: Reg, of: Option<Reg>) {
            if (self.scale & 1) != 0 {
                let skip = self.new_label();
                self.asm.mov_ri32(Reg::Rax, 1);
                self.asm.shl_ri64(Reg::Rax, 32);
                self.asm.add_rr64(t, Reg::Rax);
                if let Some(r) = of {
                    self.asm.setcc(Cc::O, r);
                }
                self.asm.test_rr32(t, t);
                self.jcc(Cc::Ne, skip);
                self.asm.bt_ri64(t, 32);
                self.jcc(Cc::B, skip);
                self.asm.btr_ri64(t, 33);
                self.bind(skip);
                self.asm.btr_ri64(t, 32);
                self.asm.shr_ri64(t, 32);
                self.asm.shl_ri64(t, 32);
                return;
            }
            if self.scale == 2 {
                let keep2 = self.new_label();
                self.asm.mov_ri32(Reg::Rax, 1 << 30);
                self.asm.add_rr64(t, Reg::Rax);
                if let Some(r) = of {
                    self.asm.setcc(Cc::O, r);
                }
                self.asm.mov_rr32(Reg::Rax, t);
                self.asm.and_ri32(Reg::Rax, 0x8000_0000u32 as i32);
                self.asm.test_ri32(t, 0x7FFF_FF00);
                self.jcc(Cc::Ne, keep2);
                self.asm.xor_rr32(Reg::Rax, Reg::Rax);
                self.bind(keep2);
                self.asm.shr_ri64(t, 32);
                self.asm.shl_ri64(t, 32);
                self.asm.or_rr64(t, Reg::Rax);
                return;
            }
            let keep = self.new_label();
            self.asm.mov_ri32(Reg::Rax, 0x8000_0000);
            self.asm.add_rr64(t, Reg::Rax);
            if let Some(r) = of {
                self.asm.setcc(Cc::O, r);
            }
            self.asm.test_rr32(t, t);
            self.jcc(Cc::Ne, keep);
            self.asm.btr_ri64(t, 32);
            self.bind(keep);
            self.asm.shr_ri64(t, 32);
            self.asm.shl_ri64(t, 32);
        }

        fn sm_sat(&mut self, t: Reg, rounded: bool, w: u8) {
            if !self.sm {
                return;
            }
            let slow = self.new_label();
            let back = self.new_label();
            self.asm.mov_rr64(Reg::Rax, t);
            self.asm.sar_ri64(Reg::Rax, 55);
            self.asm.add_ri64(Reg::Rax, 1);
            self.asm.cmp_ri64(Reg::Rax, 1);
            self.jcc(Cc::A, slow);
            self.bind(back);
            self.deferred.push(Deferred::SmSat { slow, back, acc_reg: t, rounded, w });
        }

        fn alu_src(&mut self, op: u32, d: usize) {
            if op < 0x20 {
                let other = self.use_acc(d ^ 1);
                self.asm.mov_rr64(Reg::Rcx, other);
            } else if op < 0x40 {
                let (hi, lo) =
                    if op >= 0x30 { (DSP_REG_Y1, DSP_REG_Y0) } else { (DSP_REG_X1, DSP_REG_X0) };
                self.asm.mov_rm32(Reg::Rcx, rg(hi));
                self.asm.shl_ri64(Reg::Rcx, 40);
                self.asm.sar_ri64(Reg::Rcx, 8);
                self.asm.mov_rm32(Reg::Rdx, rg(lo));
                self.asm.shl_ri64(Reg::Rdx, 8);
                self.asm.or_rr64(Reg::Rcx, Reg::Rdx);
            } else {
                const SRC: [usize; 4] = [DSP_REG_X0, DSP_REG_Y0, DSP_REG_X1, DSP_REG_Y1];
                self.asm.mov_rm32(Reg::Rcx, rg(SRC[((op >> 4) & 3) as usize]));
                self.asm.shl_ri32(Reg::Rcx, 8);
                self.asm.movsxd(Reg::Rcx, Reg::Rcx);
                self.asm.shl_ri64(Reg::Rcx, 24);
            }
        }

        fn alu_addsub(&mut self, op: u32, d: usize, what: u8, live: u8) {
            let w = (F_E | F_U | F_N | F_Z | F_V | F_C) & live;
            self.alu_src(op, d);
            let t = self.use_acc(d);
            if self.lazy_ops() {
                self.asm.mov_rr64(Reg::Rbp, t);
                self.asm.mov_mr64(slot(6), Reg::Rcx);
                if what == 2 {
                    self.asm.cmp_rr64(t, Reg::Rcx);
                } else if what == 0 {
                    self.asm.add_rr64(t, Reg::Rcx);
                } else {
                    self.asm.sub_rr64(t, Reg::Rcx);
                }
                self.set_l_on(Cc::O);
                self.lazy_mark(if what == 0 { 2 } else { 3 }, w);
                if what != 2 {
                    self.def_acc(d);
                }
                return;
            }
            let res = if what == 2 {
                self.asm.mov_rr64(Reg::Rdi, t);
                Reg::Rdi
            } else {
                t
            };
            if w != 0 {
                self.asm.xor_rr32(Reg::Rsi, Reg::Rsi);
            }
            if what == 0 {
                self.asm.add_rr64(res, Reg::Rcx);
            } else {
                self.asm.sub_rr64(res, Reg::Rcx);
            }
            if (w & F_C) != 0 {
                self.asm.setcc(Cc::B, Reg::Rsi);
            }
            if (w & F_V) != 0 {
                self.asm.setcc(Cc::O, Reg::Rax);
                self.asm.movzx_r32_r8(Reg::Rax, Reg::Rax);
                self.asm.lea(Reg::Rsi, Mem::sib(Reg::Rsi, Reg::Rax, 2, 0));
            }
            self.set_l_on(Cc::O);
            self.sm_sat(res, false, w);
            self.flags_out(res, w, false);
            if what != 2 {
                self.def_acc(d);
            }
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
                self.s24(Reg::Rax, PAIRS[pr][0]);
                if PAIRS[pr][1] == PAIRS[pr][0] {
                    self.asm.mov_rr64(Reg::Rcx, Reg::Rax);
                } else {
                    self.s24(Reg::Rcx, PAIRS[pr][1]);
                }
                self.asm.imul_rr64(Reg::Rax, Reg::Rcx);
                self.asm.sar_ri64(Reg::Rax, 7);
                if minus {
                    self.asm.neg_r64(Reg::Rax);
                }
                if w != 0 {
                    self.asm.xor_rr32(Reg::Rsi, Reg::Rsi);
                }
                let t = Self::accr(d);
                if mac && round {
                    self.asm.add_rr64(t, Reg::Rax);
                    self.asm.setcc(Cc::O, Reg::Rdx);
                    self.rnd(t, Some(Reg::Rcx));
                    self.asm.xor_rr32(Reg::Rdx, Reg::Rcx);
                    self.asm.movzx_r32_r8(Reg::Rdx, Reg::Rdx);
                    if (w & F_V) != 0 {
                        self.asm.lea(Reg::Rsi, Mem::sib(Reg::Rsi, Reg::Rdx, 2, 0));
                    }
                    self.asm.test_rr32(Reg::Rdx, Reg::Rdx);
                    self.set_l_on(Cc::Ne);
                } else if mac && self.lazy_ops() {
                    self.asm.mov_rr64(Reg::Rbp, t);
                    self.asm.mov_mr64(slot(6), Reg::Rax);
                    self.asm.add_rr64(t, Reg::Rax);
                    self.set_l_on(Cc::O);
                    self.lazy_mark(2, w);
                    self.def_acc(d);
                    return;
                } else if mac {
                    self.asm.add_rr64(t, Reg::Rax);
                    if (w & F_V) != 0 {
                        self.asm.setcc(Cc::O, Reg::Rdx);
                        self.asm.movzx_r32_r8(Reg::Rdx, Reg::Rdx);
                        self.asm.lea(Reg::Rsi, Mem::sib(Reg::Rsi, Reg::Rdx, 2, 0));
                    }
                    self.set_l_on(Cc::O);
                } else {
                    self.asm.mov_rr64(t, Reg::Rax);
                    if round {
                        self.rnd(t, None);
                    }
                }
                self.sm_sat(t, round, w);
                self.def_acc(d);
                self.flags_out(t, w, !mac);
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
                        self.asm.mov_rm32(Reg::Rax, rg(SRC[((op >> 4) & 3) as usize]));
                        self.asm.shl_ri32(Reg::Rax, 8);
                        self.asm.movsxd(t, Reg::Rax);
                        self.asm.shl_ri64(t, 24);
                        self.def_acc(d);
                    }
                    k => {
                        let w = (F_N | F_Z | F_V) & live;
                        let t = self.use_acc(d);
                        self.asm.mov_rm32(Reg::Rcx, rg(SRC[((op >> 4) & 3) as usize]));
                        self.asm.shl_ri64(Reg::Rcx, 32);
                        if k == 2 {
                            self.asm.or_rr64(t, Reg::Rcx);
                        } else if k == 3 {
                            self.asm.xor_rr64(t, Reg::Rcx);
                        } else {
                            self.asm.mov_ri64(Reg::Rdx, 0xFF00_0000_FFFF_FFFF);
                            self.asm.or_rr64(Reg::Rcx, Reg::Rdx);
                            self.asm.and_rr64(t, Reg::Rcx);
                        }
                        self.def_acc(d);
                        if w != 0 {
                            self.asm.xor_rr32(Reg::Rsi, Reg::Rsi);
                            self.asm.mov_rr64(Reg::Rax, t);
                            self.asm.shl_ri64(Reg::Rax, 8);
                            self.asm.shr_ri64(Reg::Rax, 40);
                            self.asm.test_rr32(Reg::Rax, Reg::Rax);
                            if (w & F_Z) != 0 {
                                self.asm.setcc(Cc::E, Reg::Rdx);
                                self.asm.movzx_r32_r8(Reg::Rdx, Reg::Rdx);
                                self.asm.lea(Reg::Rsi, Mem::sib(Reg::Rsi, Reg::Rdx, 4, 0));
                            }
                            if (w & F_N) != 0 {
                                self.asm.shr_ri32(Reg::Rax, 23);
                                self.asm.lea(Reg::Rsi, Mem::sib(Reg::Rsi, Reg::Rax, 8, 0));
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
                    self.asm.mov_rr64(Self::accr(d), other);
                    self.def_acc(d);
                }
                0x03 | 0x0B => {
                    let w = (F_E | F_U | F_N | F_Z | F_V) & live;
                    if w == 0 {
                        return;
                    }
                    let t = self.use_acc(d);
                    self.asm.xor_rr32(Reg::Rsi, Reg::Rsi);
                    self.flags_out(t, w, true);
                }
                0x05 | 0x0D => self.alu_addsub(op, d, 2, live),
                0x10 | 0x18 | 0x20 | 0x28 | 0x30 | 0x38 => self.alu_addsub(op, d, 0, live),
                0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C => self.alu_addsub(op, d, 1, live),
                0x11 | 0x19 => {
                    let w = (F_E | F_U | F_N | F_Z | F_V) & live;
                    let t = self.use_acc(d);
                    if w != 0 {
                        self.asm.xor_rr32(Reg::Rsi, Reg::Rsi);
                    }
                    self.rnd(t, Some(Reg::Rcx));
                    self.def_acc(d);
                    self.asm.movzx_r32_r8(Reg::Rcx, Reg::Rcx);
                    if (w & F_V) != 0 {
                        self.asm.lea(Reg::Rsi, Mem::sib(Reg::Rsi, Reg::Rcx, 2, 0));
                    }
                    self.asm.test_rr32(Reg::Rcx, Reg::Rcx);
                    self.set_l_on(Cc::Ne);
                    self.sm_sat(t, true, w);
                    self.flags_out(t, w, false);
                }
                0x13 | 0x1B => {
                    let w = (F_E | F_U | F_N | F_Z | F_V) & live;
                    let t = Self::accr(d);
                    self.asm.xor_rr32(t, t);
                    self.def_acc(d);
                    if w != 0 {
                        self.asm.mov_ri32(Reg::Rsi, u32::from(w & (F_U | F_Z)));
                        self.sr_merge(w);
                    }
                }
                0x32 | 0x3A => {
                    let w = (F_E | F_U | F_N | F_Z | F_V | F_C) & live;
                    let t = self.use_acc(d);
                    if w != 0 {
                        self.asm.xor_rr32(Reg::Rsi, Reg::Rsi);
                    }
                    self.asm.shl_ri64(t, 1);
                    if (w & F_C) != 0 {
                        self.asm.setcc(Cc::B, Reg::Rsi);
                    }
                    if (w & F_V) != 0 {
                        self.asm.setcc(Cc::O, Reg::Rax);
                        self.asm.movzx_r32_r8(Reg::Rax, Reg::Rax);
                        self.asm.lea(Reg::Rsi, Mem::sib(Reg::Rsi, Reg::Rax, 2, 0));
                    }
                    self.set_l_on(Cc::O);
                    self.sm_sat(t, false, w);
                    self.def_acc(d);
                    self.flags_out(t, w, false);
                }
                0x22 | 0x2A => {
                    let w = (F_E | F_U | F_N | F_Z | F_V | F_C) & live;
                    let t = self.use_acc(d);
                    if w != 0 {
                        self.asm.xor_rr32(Reg::Rsi, Reg::Rsi);
                    }
                    self.asm.bt_ri64(t, 8);
                    if (w & F_C) != 0 {
                        self.asm.setcc(Cc::B, Reg::Rsi);
                    }
                    self.asm.sar_ri64(t, 9);
                    self.asm.shl_ri64(t, 8);
                    self.sm_sat(t, false, w);
                    self.def_acc(d);
                    self.flags_out(t, w, false);
                }
                0x26 | 0x2E | 0x36 | 0x3E => {
                    let w = (F_E | F_U | F_N | F_Z | F_V) & live;
                    let t = self.use_acc(d);
                    if w != 0 {
                        self.asm.xor_rr32(Reg::Rsi, Reg::Rsi);
                    }
                    self.asm.mov_ri64(Reg::Rax, 0x8000_0000_0000_0000);
                    self.asm.cmp_rr64(t, Reg::Rax);
                    self.asm.setcc(Cc::E, Reg::Rdx);
                    self.asm.movzx_r32_r8(Reg::Rdx, Reg::Rdx);
                    self.asm.mov_rr64(Reg::Rax, t);
                    self.asm.neg_r64(Reg::Rax);
                    if op == 0x36 || op == 0x3E {
                        self.asm.mov_rr64(t, Reg::Rax);
                    } else {
                        self.asm.test_rr64(t, t);
                        self.asm.cmovs_rr64(t, Reg::Rax);
                    }
                    self.def_acc(d);
                    if (w & F_V) != 0 {
                        self.asm.lea(Reg::Rsi, Mem::sib(Reg::Rsi, Reg::Rdx, 2, 0));
                    }
                    self.asm.test_rr32(Reg::Rdx, Reg::Rdx);
                    self.set_l_on(Cc::Ne);
                    self.sm_sat(t, false, w);
                    self.flags_out(t, w, false);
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
            self.asm.mov_rr64(ARG0, Reg::Rbx);
            self.asm.mov_ri32(ARG1, op);
            self.asm.mov_ri32(ARG2, u32::from(self.sm));
            self.call_fn(h_alu as *const () as usize);
            self.unspill();
        }

        fn pm(&mut self, w: u32, w2: u32, live: u8) {
            let t = (w >> 20) & 0xF;
            let op = w & 0xFF;
            if t == 0 {
                let memspace = (w >> 15) & 1;
                let numreg = ((w >> 16) & 1) as usize;
                let (_imm, st) = self.ea((w >> 11) & 7, ((w >> 8) & 7) as usize, Reg::R10, w2);
                self.accu24(numreg, Reg::R8, None);
                self.asm.mov_rm32(Reg::R9, rg(DSP_REG_X0 + ((memspace as usize) << 1)));
                self.alu(op, live);
                if let Some(sa) = st {
                    self.wr_static(memspace, sa, Reg::R8);
                } else {
                    self.wr(memspace, Reg::R10, Reg::R8, None);
                }
                self.acc_from24(numreg, Reg::R9);
                return;
            }
            if t == 1 {
                const XR: [usize; 4] = [DSP_REG_X0, DSP_REG_X1, DSP_REG_A, DSP_REG_B];
                const YR: [usize; 4] = [DSP_REG_Y0, DSP_REG_Y1, DSP_REG_A, DSP_REG_B];
                let (imm, st) = self.ea((w >> 11) & 7, ((w >> 8) & 7) as usize, Reg::R10, w2);
                let memspace = (w >> 14) & 1;
                let numreg1 = if memspace != 0 {
                    YR[((w >> 16) & 3) as usize]
                } else {
                    XR[((w >> 18) & 3) as usize]
                };
                let write1 = ((w >> 15) & 1) != 0;
                if write1 {
                    if imm {
                        self.asm.mov_rr32(Reg::R8, Reg::R10);
                    } else if let Some(sa) = st {
                        self.rd_static(memspace, sa, Reg::R8);
                    } else {
                        self.rd(memspace, Reg::R10, Reg::R8);
                    }
                } else {
                    self.src_reg(numreg1, Reg::R8);
                }
                let s2 = if memspace != 0 { (w >> 19) & 1 } else { (w >> 17) & 1 } as usize;
                self.accu24(s2, Reg::R9, None);
                self.alu(op, live);
                if write1 {
                    if numreg1 == DSP_REG_A || numreg1 == DSP_REG_B {
                        self.acc_from24(numreg1 & 1, Reg::R8);
                    } else {
                        self.asm.mov_mr32(rg(numreg1), Reg::R8);
                    }
                } else if let Some(sa) = st {
                    self.wr_static(memspace, sa, Reg::R8);
                } else {
                    self.wr(memspace, Reg::R10, Reg::R8, None);
                }
                let d2 = if memspace != 0 {
                    DSP_REG_X0 + (((w >> 18) & 1) as usize)
                } else {
                    DSP_REG_Y0 + (((w >> 16) & 1) as usize)
                };
                self.asm.mov_mr32(rg(d2), Reg::R9);
                return;
            }
            if t == 2 || t == 3 {
                if t == 2 && (w & 0x00FF_FF00) == 0x0020_0000 {
                    self.alu(op, live);
                    return;
                }
                if t == 2 && (w & 0x00FF_E000) == 0x0020_4000 {
                    let e = (w >> 8) & 0x1F;
                    let _ = self.ea((e >> 3) & 7, (e & 7) as usize, Reg::R10, w2);
                    self.alu(op, live);
                    return;
                }
                if t == 2 && (w & 0x00FC_0000) == 0x0020_0000 {
                    let srcreg = ((w >> 13) & 0x1F) as usize;
                    let dstreg = ((w >> 8) & 0x1F) as usize;
                    self.src_reg(srcreg, Reg::R8);
                    self.alu(op, live);
                    self.dst_reg(dstreg, Reg::R8, true);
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
                self.asm.mov_ri32(Reg::R8, v);
                if dstreg == DSP_REG_A || dstreg == DSP_REG_B {
                    self.acc_from24(dstreg & 1, Reg::R8);
                } else {
                    self.dst_reg(dstreg, Reg::R8, true);
                }
                return;
            }
            if t == 4 && (w & 0x00F4_0000) == 0x0040_0000 {
                let value = (w >> 8) & 0x3F;
                let st = if (w & (1 << 14)) != 0 {
                    self.ea((w >> 11) & 7, ((w >> 8) & 7) as usize, Reg::R10, w2).1
                } else {
                    self.asm.mov_ri32(Reg::R10, value);
                    Some(value)
                };
                let numreg = (((w >> 16) & 3) | ((w >> 17) & 4)) as usize;
                let wrd = ((w >> 15) & 1) != 0;
                if wrd {
                    if let Some(sa) = st {
                        self.rd_static(DSP_SPACE_X, sa, Reg::R8);
                        self.rd_static(DSP_SPACE_Y, sa, Reg::R9);
                    } else {
                        self.rd(DSP_SPACE_X, Reg::R10, Reg::R8);
                        self.rd(DSP_SPACE_Y, Reg::R10, Reg::R9);
                    }
                } else {
                    match numreg {
                        0 | 1 => {
                            let acc_r = self.use_acc(numreg);
                            self.s_bit(acc_r);
                            self.asm.mov_rr64(Reg::Rax, acc_r);
                            self.asm.shr_ri64(Reg::Rax, 32);
                            self.asm.and_ri32(Reg::Rax, 0x00FF_FFFF);
                            self.asm.mov_rr32(Reg::R8, Reg::Rax);
                            self.asm.mov_rr64(Reg::Rax, acc_r);
                            self.asm.shr_ri64(Reg::Rax, 8);
                            self.asm.and_ri32(Reg::Rax, 0x00FF_FFFF);
                            self.asm.mov_rr32(Reg::R9, Reg::Rax);
                        }
                        2 => {
                            self.asm.mov_rm32(Reg::R8, rg(DSP_REG_X1));
                            self.asm.mov_rm32(Reg::R9, rg(DSP_REG_X0));
                        }
                        3 => {
                            self.asm.mov_rm32(Reg::R8, rg(DSP_REG_Y1));
                            self.asm.mov_rm32(Reg::R9, rg(DSP_REG_Y0));
                        }
                        4 | 5 => self.accu24(numreg & 1, Reg::R8, Some(Reg::R9)),
                        6 => {
                            self.accu24(0, Reg::R8, None);
                            self.accu24(1, Reg::R9, None);
                        }
                        _ => {
                            self.accu24(1, Reg::R8, None);
                            self.accu24(0, Reg::R9, None);
                        }
                    }
                }
                self.alu(op, live);
                if wrd {
                    match numreg {
                        0 | 1 => {
                            let acc_r = self.use_acc(numreg);
                            self.asm.shr_ri64(acc_r, 56);
                            self.asm.shl_ri64(acc_r, 56);
                            self.asm.mov_rr32(Reg::Rax, Reg::R8);
                            self.asm.shl_ri64(Reg::Rax, 32);
                            self.asm.or_rr64(acc_r, Reg::Rax);
                            self.asm.mov_rr32(Reg::Rax, Reg::R9);
                            self.asm.shl_ri64(Reg::Rax, 8);
                            self.asm.or_rr64(acc_r, Reg::Rax);
                            self.def_acc(numreg);
                        }
                        2 => {
                            self.asm.mov_mr32(rg(DSP_REG_X1), Reg::R8);
                            self.asm.mov_mr32(rg(DSP_REG_X0), Reg::R9);
                        }
                        3 => {
                            self.asm.mov_mr32(rg(DSP_REG_Y1), Reg::R8);
                            self.asm.mov_mr32(rg(DSP_REG_Y0), Reg::R9);
                        }
                        4 | 5 => {
                            let acc_r = Self::accr(numreg & 1);
                            self.asm.mov_rr32(Reg::Rax, Reg::R8);
                            self.asm.shl_ri32(Reg::Rax, 8);
                            self.asm.movsxd(acc_r, Reg::Rax);
                            self.asm.shl_ri64(acc_r, 24);
                            self.asm.mov_rr32(Reg::Rax, Reg::R9);
                            self.asm.shl_ri64(Reg::Rax, 8);
                            self.asm.or_rr64(acc_r, Reg::Rax);
                            self.def_acc(numreg & 1);
                        }
                        6 => {
                            self.acc_from24(0, Reg::R8);
                            self.acc_from24(1, Reg::R9);
                        }
                        _ => {
                            self.acc_from24(1, Reg::R8);
                            self.acc_from24(0, Reg::R9);
                        }
                    }
                } else if let Some(sa) = st {
                    self.wr_static(DSP_SPACE_X, sa, Reg::R8);
                    self.wr_static(DSP_SPACE_Y, sa, Reg::R9);
                } else {
                    self.wr(DSP_SPACE_X, Reg::R10, Reg::R8, None);
                    self.wr(DSP_SPACE_Y, Reg::R10, Reg::R9, None);
                }
                return;
            }
            if (4..=7).contains(&t) {
                let value = (w >> 8) & 0x3F;
                let (imm, st) = if (w & (1 << 14)) != 0 {
                    self.ea((w >> 11) & 7, ((w >> 8) & 7) as usize, Reg::R10, w2)
                } else {
                    (false, Some(value))
                };
                let memspace = (w >> 19) & 1;
                let numreg = (((w >> 16) & 7) | ((w >> 17) & (3 << 3))) as usize;
                let wrd = ((w >> 15) & 1) != 0;
                if wrd {
                    if imm {
                        self.asm.mov_ri32(Reg::R8, st.unwrap_or(0));
                    } else if let Some(sa) = st {
                        self.rd_static(memspace, sa, Reg::R8);
                    } else {
                        self.rd(memspace, Reg::R10, Reg::R8);
                    }
                } else {
                    self.src_reg(numreg, Reg::R8);
                }
                self.alu(op, live);
                if wrd {
                    self.dst_reg(numreg, Reg::R8, true);
                } else if let Some(sa) = st {
                    self.wr_static(memspace, sa, Reg::R8);
                } else {
                    self.wr(memspace, Reg::R10, Reg::R8, None);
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
            let _ = self.ea((ea1 >> 3) & 7, (ea1 & 7) as usize, Reg::R10, w2);
            let _ = self.ea((ea2 >> 3) & 7, (ea2 & 7) as usize, Reg::R11, w2);
            const XR: [usize; 4] = [DSP_REG_X0, DSP_REG_X1, DSP_REG_A, DSP_REG_B];
            const YR: [usize; 4] = [DSP_REG_Y0, DSP_REG_Y1, DSP_REG_A, DSP_REG_B];
            let numreg1 = XR[((w >> 18) & 3) as usize];
            let numreg2 = YR[((w >> 16) & 3) as usize];
            let w1 = ((w >> 15) & 1) != 0;
            let w2b = ((w >> 22) & 1) != 0;
            if w1 {
                self.rd(DSP_SPACE_X, Reg::R10, Reg::R8);
            } else {
                self.src_reg(numreg1, Reg::R8);
            }
            if w2b {
                self.rd(DSP_SPACE_Y, Reg::R11, Reg::R9);
            } else {
                self.src_reg(numreg2, Reg::R9);
            }
            self.alu(op, live);
            if w1 {
                if numreg1 == DSP_REG_A || numreg1 == DSP_REG_B {
                    self.acc_from24(numreg1 & 1, Reg::R8);
                } else {
                    self.asm.mov_mr32(rg(numreg1), Reg::R8);
                }
            } else {
                self.wr(DSP_SPACE_X, Reg::R10, Reg::R8, None);
            }
            if w2b {
                if numreg2 == DSP_REG_A || numreg2 == DSP_REG_B {
                    self.acc_from24(numreg2 & 1, Reg::R9);
                } else {
                    self.asm.mov_mr32(rg(numreg2), Reg::R9);
                }
            } else {
                self.wr(DSP_SPACE_Y, Reg::R11, Reg::R9, None);
            }
        }

        fn write_reg(&mut self, numreg: usize, v: Reg) {
            if numreg == DSP_REG_A || numreg == DSP_REG_B {
                let i = numreg & 1;
                self.flush();
                self.acc[i] = AccState::None;
                self.asm.mov_mi32(rg(DSP_REG_A0 + i), 0);
                self.asm.mov_mr32(rg(DSP_REG_A1 + i), v);
                self.asm.mov_rr32(Reg::Rax, v);
                self.asm.shl_ri32(Reg::Rax, 8);
                self.asm.sar_ri32(Reg::Rax, 31);
                self.asm.and_ri32(Reg::Rax, 0xFF);
                self.asm.mov_mr32(rg(DSP_REG_A2 + i), Reg::Rax);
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
            self.jmp(self.loop_head);
        }

        fn transfer_plain(&mut self, to: u32) {
            self.transfer_plain_mode(to, self.mode);
        }

        fn transfer_plain_mode(&mut self, to: u32, target_mode: usize) {
            if to == self.pc0 && target_mode == self.mode {
                self.back_edge();
                return;
            }
            if self.lazy_pending {
                self.materialize();
            }
            if (to as usize) < DSP_PRAM_SIZE {
                self.warm_up();
                let w = self.warm_table[target_mode][to as usize];
                if !w.is_null() {
                    self.asm.jmp_abs(w as usize);
                    return;
                }
            } else {
                self.flush_state(self.acc);
            }
            let site_off = self.asm.pos();
            let disp_off = self.asm.jmp_rel32_placeholder();
            let stub_off = self.asm.pos();
            self.asm.patch_rel32_local(disp_off, stub_off);
            if (to as usize) < DSP_PRAM_SIZE {
                self.acc_store(0);
                self.acc_store(1);
            }
            self.asm.mov_mi32(Mem::disp(Reg::Rbx, OFF_PC), to);
            if (to as usize) < DSP_PRAM_SIZE {
                let site_abs = self.asm.abs_addr(site_off) as u64;
                self.asm.mov_rr64(ARG0, Reg::R15);
                self.asm.mov_ri64(ARG1, site_abs);
                self.call_fn(h_link as *const () as usize);
                self.asm.test_rr64(Reg::Rax, Reg::Rax);
                self.asm.jcc_abs(Cc::E, self.exit_code);
                self.asm.jmp_r64(Reg::Rax);
            } else {
                self.asm.jmp_abs(self.exit_code);
            }
        }

        fn transfer(&mut self, to: u32) {
            let la = to.wrapping_sub(1) & 0x00FF_FFFF;
            if to >= 1 && la <= 0xFFFF && self.la_cand[la as usize] != 0 {
                let plain = self.new_label();
                let end = self.new_label();
                self.asm.test_mi32(rg(DSP_REG_SR), SR_LF);
                self.jcc(Cc::E, plain);
                self.asm.cmp_mi32(rg(DSP_REG_LA), la as i32);
                self.jcc(Cc::Ne, plain);
                self.asm.mov_rm32(Reg::Rax, rg(DSP_REG_LC));
                self.asm.dec_r32(Reg::Rax);
                self.asm.and_ri32(Reg::Rax, 0xFFFF);
                self.asm.mov_mr32(rg(DSP_REG_LC), Reg::Rax);
                self.jcc(Cc::E, end);

                let other = self.new_label();
                self.asm.mov_rm32(Reg::Rax, rg(DSP_REG_SSH));
                self.asm.cmp_ri32(Reg::Rax, self.pc0 as i32);
                self.jcc(Cc::Ne, other);
                if self.inner_ok {
                    self.warm_up();
                    self.jmp(self.inner_head);
                } else {
                    self.back_edge();
                }
                self.bind(other);
                let start = self.la_start[la as usize];
                if start != 0 && start != self.pc0 && (start as usize) < DSP_PRAM_SIZE {
                    let elsewhere = self.new_label();
                    self.asm.cmp_ri32(Reg::Rax, start as i32);
                    self.jcc(Cc::Ne, elsewhere);
                    let was = self.lazy_pending;
                    self.transfer_plain(start);
                    self.lazy_pending = was;
                    self.bind(elsewhere);
                }
                {
                    self.asm.mov_mr32(Mem::disp(Reg::Rbx, OFF_PC), Reg::Rax);
                    if self.lazy_pending {
                        self.materialize();
                    }
                    self.flush_state(self.acc);
                    self.exit_dyn();
                }

                self.bind(end);
                if self.inner_ok {
                    self.bind(self.inner_end);
                }
                {
                    let bad = self.new_label();
                    if self.lazy_pending {
                        self.materialize();
                    }
                    let was = self.lazy_pending;
                    self.lazy_pending = false;
                    let slow = self.new_label();
                    let fine = self.new_label();
                    self.asm.mov_rm32(Reg::Rax, rg(DSP_REG_SP));
                    self.asm.mov_rr32(Reg::Rcx, Reg::Rax);
                    self.asm.and_ri32(Reg::Rcx, 15);
                    self.asm.cmp_ri32(Reg::Rcx, 2);
                    self.jcc(Cc::B, slow);
                    self.asm.sub_ri32(Reg::Rax, 2);
                    self.asm.mov_mr32(rg(DSP_REG_SP), Reg::Rax);
                    self.asm.mov_rm32(Reg::Rdx, rg(DSP_REG_SSL));
                    self.asm.and_ri32(Reg::Rdx, SR_LF as i32);
                    self.asm.mov_rm32(Reg::Rsi, rg(DSP_REG_SR));
                    self.asm.and_ri32(Reg::Rsi, (!SR_LF) as i32);
                    self.asm.or_rr32(Reg::Rsi, Reg::Rdx);
                    self.asm.mov_mr32(rg(DSP_REG_SR), Reg::Rsi);
                    self.asm.mov_rm32(Reg::Rax, Mem::sib(Reg::Rbx, Reg::Rcx, 4, OFF_SSH - 4));
                    self.asm.mov_mr32(rg(DSP_REG_LA), Reg::Rax);
                    self.asm.mov_rm32(Reg::Rsi, Mem::sib(Reg::Rbx, Reg::Rcx, 4, OFF_SSL - 4));
                    self.asm.mov_mr32(rg(DSP_REG_LC), Reg::Rsi);
                    self.asm.mov_rm32(Reg::Rsi, Mem::sib(Reg::Rbx, Reg::Rcx, 4, OFF_SSH - 8));
                    self.asm.mov_mr32(rg(DSP_REG_SSH), Reg::Rsi);
                    self.asm.mov_rm32(Reg::Rsi, Mem::sib(Reg::Rbx, Reg::Rcx, 4, OFF_SSL - 8));
                    self.asm.mov_mr32(rg(DSP_REG_SSL), Reg::Rsi);
                    self.asm.test_rr32(Reg::Rdx, Reg::Rdx);
                    self.jcc(Cc::E, fine);
                    self.asm.movzx_r32_r16(Reg::Rax, Reg::Rax);
                    self.asm.mov_ri64(Reg::Rcx, self.la_cand.as_ptr() as u64);
                    self.asm.cmp_mi8(Mem::sib(Reg::Rcx, Reg::Rax, 1, 0), 0);
                    self.jcc(Cc::E, bad);
                    self.bind(fine);
                    self.transfer_plain(to);
                    self.bind(slow);
                    self.asm.mov_rr64(ARG0, Reg::R15);
                    self.asm.mov_ri32(ARG1, self.mode as u32);
                    self.call_fn(h_loop_end as *const () as usize);
                    self.asm.test_rr8(Reg::Rax, Reg::Rax);
                    self.jcc(Cc::Ne, fine);
                    self.bind(bad);
                    self.flush_state(self.acc);
                    self.asm.mov_mi32(Mem::disp(Reg::Rbx, OFF_PC), to);
                    self.asm.jmp_abs(self.exit_code);
                    self.lazy_pending = was;
                }
                self.bind(plain);
            }
            self.transfer_plain(to);
        }

        fn jcc_dsp(&mut self, cc: u32, lbl: LabelId) {
            self.asm.mov_rm32(Reg::Rax, rg(DSP_REG_SR));
            let neg = cc >= 8;
            let br = if neg { Cc::Ne } else { Cc::E };
            match cc & 7 {
                0 => {
                    self.asm.test_ri32(Reg::Rax, u32::from(F_C));
                    self.jcc(br, lbl);
                }
                2 => {
                    self.asm.test_ri32(Reg::Rax, u32::from(F_Z));
                    self.jcc(br, lbl);
                }
                3 => {
                    self.asm.test_ri32(Reg::Rax, u32::from(F_N));
                    self.jcc(br, lbl);
                }
                5 => {
                    self.asm.test_ri32(Reg::Rax, u32::from(F_E));
                    self.jcc(br, lbl);
                }
                6 => {
                    self.asm.test_ri32(Reg::Rax, u32::from(F_L));
                    self.jcc(br, lbl);
                }
                1 => {
                    self.asm.mov_rr32(Reg::Rcx, Reg::Rax);
                    self.asm.shr_ri32(Reg::Rcx, 2);
                    self.asm.xor_rr32(Reg::Rcx, Reg::Rax);
                    self.asm.test_ri32(Reg::Rcx, 2);
                    self.jcc(br, lbl);
                }
                7 => {
                    self.asm.mov_rr32(Reg::Rcx, Reg::Rax);
                    self.asm.shr_ri32(Reg::Rcx, 2);
                    self.asm.xor_rr32(Reg::Rcx, Reg::Rax);
                    self.asm.mov_rr32(Reg::Rdx, Reg::Rax);
                    self.asm.shr_ri32(Reg::Rdx, 1);
                    self.asm.or_rr32(Reg::Rcx, Reg::Rdx);
                    self.asm.test_ri32(Reg::Rcx, 2);
                    self.jcc(br, lbl);
                }
                _ => {
                    self.asm.mov_rr32(Reg::Rcx, Reg::Rax);
                    self.asm.not_r32(Reg::Rcx);
                    self.asm.mov_rr32(Reg::Rdx, Reg::Rcx);
                    self.asm.shr_ri32(Reg::Rdx, 1);
                    self.asm.and_rr32(Reg::Rcx, Reg::Rdx);
                    self.asm.shr_ri32(Reg::Rcx, 2);
                    self.asm.or_rr32(Reg::Rcx, Reg::Rax);
                    self.asm.test_ri32(Reg::Rcx, 4);
                    self.jcc(br, lbl);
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
                    self.asm.mov_rm32(Reg::Rax, rg(DSP_REG_LC));
                    self.asm.mov_mr32(rg(DSP_REG_LCSAVE), Reg::Rax);
                    if ins.count > 1 {
                        self.asm.sub_ri64(Reg::R14, (ins.count - 1) as i32);
                    }
                    self.asm.mov_mi64(slot(4), ins.count as i32);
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
                    self.asm.dec_m64(slot(4));
                    self.jcc(Cc::Ne, lp);
                    self.asm.mov_rm32(Reg::Rax, rg(DSP_REG_LCSAVE));
                    self.asm.mov_mr32(rg(DSP_REG_LC), Reg::Rax);
                }
                Kind::MoveXyImm => {
                    let w = ins.w;
                    let xxx = (((w >> 11) & 0x3F) << 1) + ((w >> 6) & 1);
                    let read_to_reg = ((w >> 4) & 1) != 0;
                    let n = ((w >> 8) & 7) as usize;
                    let numreg = (w & 0xF) as usize;
                    self.asm.mov_rm32(Reg::R10, rg(DSP_REG_R0 + n));
                    self.asm.add_ri32(Reg::R10, sext(7, xxx));
                    self.asm.and_ri32(Reg::R10, 0x00FF_FFFF);
                    if !read_to_reg {
                        self.src_reg(numreg, Reg::R8);
                        if ins.space == DSP_SPACE_X {
                            let ex = self.new_label();
                            self.wr(ins.space, Reg::R10, Reg::R8, Some(ex));
                            self.deferred.push(Deferred::AfterExit {
                                ex,
                                acc: self.acc,
                                k_done: self.k + 1,
                                next,
                            });
                        } else {
                            self.wr(ins.space, Reg::R10, Reg::R8, None);
                        }
                    } else {
                        self.rd(ins.space, Reg::R10, Reg::R8);
                        self.write_reg(numreg, Reg::R8);
                    }
                }
                Kind::MoveXLong => {
                    let w = ins.w;
                    let read_to_reg = ((w >> 6) & 1) != 0;
                    let n = ((w >> 8) & 7) as usize;
                    let numreg = (w & 0x3F) as usize;
                    self.asm.mov_rm32(Reg::R10, rg(DSP_REG_R0 + n));
                    self.asm.add_ri32(Reg::R10, (ins.w2 & 0x00FF_FFFF) as i32);
                    self.asm.and_ri32(Reg::R10, 0x00FF_FFFF);
                    if !read_to_reg {
                        self.src_reg(numreg, Reg::R8);
                        let ex = self.new_label();
                        self.wr(DSP_SPACE_X, Reg::R10, Reg::R8, Some(ex));
                        self.deferred.push(Deferred::AfterExit {
                            ex,
                            acc: self.acc,
                            k_done: self.k + 1,
                            next,
                        });
                    } else {
                        self.rd(DSP_SPACE_X, Reg::R10, Reg::R8);
                        self.write_reg(numreg, Reg::R8);
                    }
                }
                Kind::AluImm => {
                    let d = ins.id;
                    if ins.iop <= 2 {
                        let w = (F_E | F_U | F_N | F_Z | F_V | F_C) & ins.live;
                        let t = self.use_acc(d);
                        if ins.isext {
                            self.asm.mov_ri32(Reg::Rcx, ins.ix << 8);
                            self.asm.movsxd(Reg::Rcx, Reg::Rcx);
                            self.asm.shl_ri64(Reg::Rcx, 24);
                        } else {
                            self.asm.mov_ri32(Reg::Rcx, ins.ix);
                            self.asm.shl_ri64(Reg::Rcx, 32);
                        }
                        if self.lazy_ops() {
                            self.asm.mov_rr64(Reg::Rbp, t);
                            self.asm.mov_mr64(slot(6), Reg::Rcx);
                            if ins.iop == 2 {
                                self.asm.cmp_rr64(t, Reg::Rcx);
                            } else if ins.iop == 0 {
                                self.asm.add_rr64(t, Reg::Rcx);
                            } else {
                                self.asm.sub_rr64(t, Reg::Rcx);
                            }
                            self.set_l_on(Cc::O);
                            self.lazy_mark(if ins.iop == 0 { 2 } else { 3 }, w);
                            if ins.iop != 2 {
                                self.def_acc(d);
                            }
                            return;
                        }
                        let res = if ins.iop == 2 {
                            self.asm.mov_rr64(Reg::Rdi, t);
                            Reg::Rdi
                        } else {
                            t
                        };
                        if w != 0 {
                            self.asm.xor_rr32(Reg::Rsi, Reg::Rsi);
                        }
                        if ins.iop == 0 {
                            self.asm.add_rr64(res, Reg::Rcx);
                        } else {
                            self.asm.sub_rr64(res, Reg::Rcx);
                        }
                        if (w & F_C) != 0 {
                            self.asm.setcc(Cc::B, Reg::Rsi);
                        }
                        if (w & F_V) != 0 {
                            self.asm.setcc(Cc::O, Reg::Rax);
                            self.asm.movzx_r32_r8(Reg::Rax, Reg::Rax);
                            self.asm.lea(Reg::Rsi, Mem::sib(Reg::Rsi, Reg::Rax, 2, 0));
                        }
                        self.set_l_on(Cc::O);
                        self.sm_sat(res, false, w);
                        self.flags_out(res, w, false);
                        if ins.iop != 2 {
                            self.def_acc(d);
                        }
                    } else {
                        let w = (F_N | F_Z | F_V) & ins.live;
                        let t = self.use_acc(d);
                        self.asm.mov_ri32(Reg::Rcx, ins.ix);
                        self.asm.shl_ri64(Reg::Rcx, 32);
                        if ins.iop == 4 {
                            self.asm.or_rr64(t, Reg::Rcx);
                        } else {
                            self.asm.mov_ri64(Reg::Rdx, 0xFF00_0000_FFFF_FFFF);
                            self.asm.or_rr64(Reg::Rcx, Reg::Rdx);
                            self.asm.and_rr64(t, Reg::Rcx);
                        }
                        self.def_acc(d);
                        if w != 0 {
                            self.asm.xor_rr32(Reg::Rsi, Reg::Rsi);
                            self.asm.mov_rr64(Reg::Rax, t);
                            self.asm.shl_ri64(Reg::Rax, 8);
                            self.asm.shr_ri64(Reg::Rax, 40);
                            self.asm.test_rr32(Reg::Rax, Reg::Rax);
                            if (w & F_Z) != 0 {
                                self.asm.setcc(Cc::E, Reg::Rdx);
                                self.asm.movzx_r32_r8(Reg::Rdx, Reg::Rdx);
                                self.asm.lea(Reg::Rsi, Mem::sib(Reg::Rsi, Reg::Rdx, 4, 0));
                            }
                            if (w & F_N) != 0 {
                                self.asm.shr_ri32(Reg::Rax, 23);
                                self.asm.lea(Reg::Rsi, Mem::sib(Reg::Rsi, Reg::Rax, 8, 0));
                            }
                            self.sr_merge(w);
                        }
                    }
                }
                Kind::Fb2 => {
                    self.drop_accs();
                    let out = self.new_label();
                    self.asm.mov_rr64(ARG0, Reg::R15);
                    self.asm.mov_ri32(ARG1, ins.pc);
                    self.asm.mov_ri32(ARG2, next);
                    self.call_fn(h_fallback2 as *const () as usize);
                    self.asm.test_rr8(Reg::Rax, Reg::Rax);
                    self.jcc(Cc::E, out);
                    self.deferred.push(Deferred::ExitStub {
                        lbl: out,
                        acc: self.acc,
                        k_done: self.k + 1,
                        pc: None,
                        check_lazy: false,
                        dyn_exit: true,
                    });
                }
                Kind::Movep => {
                    let w = ins.w;
                    let write_periph = ((w >> 15) & 1) != 0;
                    let mode = (w >> 11) & 7;
                    let n = ((w >> 8) & 7) as usize;
                    let (imm, st) = if ins.preg < 0 {
                        self.ea(mode, n, Reg::R10, ins.w2)
                    } else {
                        (false, None)
                    };
                    if write_periph {
                        if ins.preg >= 0 {
                            self.src_reg(ins.preg as usize, Reg::R8);
                        } else if imm {
                            self.asm.mov_rr32(Reg::R8, Reg::R10);
                        } else if let Some(sa) = st {
                            self.rd_static(ins.space, sa, Reg::R8);
                        } else {
                            self.rd(ins.space, Reg::R10, Reg::R8);
                        }
                        self.spill();
                        self.asm.mov_ri32(ARG1, ins.baddr);
                        self.asm.mov_rr32(ARG2, Reg::R8);
                        if ins.bspace == DSP_SPACE_X {
                            self.asm.mov_rr64(ARG0, Reg::R15);
                            self.call_fn(h_write_x as *const () as usize);
                            self.unspill();
                            let ex = self.new_label();
                            self.asm.test_rr8(Reg::Rax, Reg::Rax);
                            self.jcc(Cc::Ne, ex);
                            self.deferred.push(Deferred::AfterExit {
                                ex,
                                acc: self.acc,
                                k_done: self.k + 1,
                                next,
                            });
                        } else {
                            self.asm.mov_rr64(ARG0, Reg::Rbx);
                            self.call_fn(h_write_y as *const () as usize);
                            self.unspill();
                        }
                    } else {
                        self.spill();
                        self.asm.mov_rr64(
                            ARG0,
                            if ins.bspace == DSP_SPACE_X { Reg::R15 } else { Reg::Rbx },
                        );
                        self.asm.mov_ri32(ARG1, ins.baddr);
                        self.call_fn(if ins.bspace == DSP_SPACE_X {
                            h_read_x as *const () as usize
                        } else {
                            h_read_y as *const () as usize
                        });
                        self.unspill_but(Reg::R8);
                        self.asm.mov_rr32(Reg::R8, Reg::Rax);
                        if ins.preg >= 0 {
                            self.write_reg(ins.preg as usize, Reg::R8);
                        } else if let Some(sa) = st {
                            self.wr_static(ins.space, sa, Reg::R8);
                        } else {
                            self.wr(ins.space, Reg::R10, Reg::R8, None);
                        }
                    }
                }
                Kind::ShiftImm => {
                    let n = ins.ix as u8;
                    let d = ins.id;
                    let src = usize::from(ins.isext);
                    let w = (F_E | F_U | F_N | F_Z | F_V | F_C) & ins.live;
                    let s = self.use_acc(src);
                    let t = Self::accr(d);
                    if w != 0 {
                        self.asm.xor_rr32(Reg::Rsi, Reg::Rsi);
                    }
                    if ins.iop != 0 {
                        self.asm.mov_rr64(Reg::Rax, s);
                        if (w & F_C) != 0 {
                            self.asm.bt_ri64(Reg::Rax, 64 - n);
                            self.asm.setcc(Cc::B, Reg::Rsi);
                        }
                        self.asm.mov_rr64(Reg::Rdx, Reg::Rax);
                        self.asm.sar_ri64(Reg::Rdx, 63 - n);
                        self.asm.add_ri64(Reg::Rdx, 1);
                        self.asm.cmp_ri64(Reg::Rdx, 1);
                        self.asm.setcc(Cc::A, Reg::Rdx);
                        self.asm.movzx_r32_r8(Reg::Rdx, Reg::Rdx);
                        if (w & F_V) != 0 {
                            self.asm.lea(Reg::Rsi, Mem::sib(Reg::Rsi, Reg::Rdx, 2, 0));
                        }
                        self.asm.test_rr32(Reg::Rdx, Reg::Rdx);
                        self.set_l_on(Cc::Ne);
                        self.asm.shl_ri64(Reg::Rax, n);
                        self.asm.mov_rr64(t, Reg::Rax);
                    } else {
                        self.asm.mov_rr64(Reg::Rax, s);
                        if (w & F_C) != 0 {
                            self.asm.bt_ri64(Reg::Rax, n + 7);
                            self.asm.setcc(Cc::B, Reg::Rsi);
                        }
                        self.asm.sar_ri64(Reg::Rax, 8 + n);
                        self.asm.shl_ri64(Reg::Rax, 8);
                        self.asm.mov_rr64(t, Reg::Rax);
                    }
                    self.sm_sat(t, false, w);
                    self.def_acc(d);
                    self.flags_out(t, w, false);
                }
                Kind::LuaRel => {
                    let w = ins.w;
                    let aa = ((w >> 4) & 0xF) + (((w >> 11) & 7) << 4);
                    let n = ((w >> 8) & 7) as usize;
                    let d = (w & 7) as usize;
                    let is_n = ((w >> 3) & 1) != 0;
                    self.asm.mov_rm32(Reg::Rax, rg(DSP_REG_R0 + n));
                    self.asm.add_ri32(Reg::Rax, sext(7, aa));
                    self.asm.and_ri32(Reg::Rax, 0x00FF_FFFF);
                    self.asm
                        .mov_mr32(rg(if is_n { DSP_REG_N0 + d } else { DSP_REG_R0 + d }), Reg::Rax);
                    if !is_n {
                        let ex = self.new_label();
                        self.asm.cmp_ri32(Reg::Rax, 0xFFFF);
                        self.jcc(Cc::A, ex);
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
                    self.asm.mov_rm32(Reg::R8, rg(DSP_REG_R0 + n));
                    let _ = self.ea((e >> 3) & 7, (e & 7) as usize, Reg::R10, 0);
                    self.asm.mov_rm32(Reg::R9, rg(DSP_REG_R0 + n));
                    self.asm.mov_mr32(rg(DSP_REG_R0 + n), Reg::R8);
                    self.asm
                        .mov_mr32(rg(if is_n { DSP_REG_N0 + d } else { DSP_REG_R0 + d }), Reg::R9);
                }
                Kind::DoImm => {
                    let bad = self.new_label();
                    let slow = self.new_label();
                    let on = self.new_label();
                    self.asm.mov_rm32(Reg::Rax, rg(DSP_REG_SP));
                    self.asm.mov_rr32(Reg::Rcx, Reg::Rax);
                    self.asm.and_ri32(Reg::Rcx, 15);
                    self.asm.cmp_ri32(Reg::Rcx, 13);
                    self.jcc(Cc::A, slow);
                    self.asm.add_ri32(Reg::Rax, 2);
                    self.asm.mov_mr32(rg(DSP_REG_SP), Reg::Rax);
                    self.asm.movzx_r32_m16(Reg::Rdx, Mem::disp(Reg::Rbx, roff(DSP_REG_LA)));
                    self.asm.mov_mr32(Mem::sib(Reg::Rbx, Reg::Rcx, 4, OFF_SSH + 4), Reg::Rdx);
                    self.asm.movzx_r32_m16(Reg::Rdx, Mem::disp(Reg::Rbx, roff(DSP_REG_LC)));
                    self.asm.mov_mr32(Mem::sib(Reg::Rbx, Reg::Rcx, 4, OFF_SSL + 4), Reg::Rdx);
                    self.asm.mov_mi32(rg(DSP_REG_LA), ins.target);
                    self.asm.movzx_r32_m16(Reg::Rdx, Mem::disp(Reg::Rbx, roff(DSP_REG_SR)));
                    self.asm.mov_mi32(Mem::sib(Reg::Rbx, Reg::Rcx, 4, OFF_SSH + 8), next & 0xFFFF);
                    self.asm.mov_mr32(Mem::sib(Reg::Rbx, Reg::Rcx, 4, OFF_SSL + 8), Reg::Rdx);
                    self.asm.mov_mi32(rg(DSP_REG_SSH), next & 0xFFFF);
                    self.asm.mov_mr32(rg(DSP_REG_SSL), Reg::Rdx);
                    self.asm.or_mi32(rg(DSP_REG_SR), SR_LF as i32);
                    self.asm.mov_mi32(rg(DSP_REG_LC), ins.count);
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
                        check_lazy: false,
                        dyn_exit: false,
                    });
                }
                Kind::LogicSr => {
                    let v = ins.ix;
                    if ins.id == 2 {
                        if ins.iop != 0 {
                            self.asm.or_mi32(rg(DSP_REG_OMR), v as i32);
                        } else {
                            self.asm.and_mi32(rg(DSP_REG_OMR), v as i32);
                        }
                    } else if ins.id == 1 {
                        if ins.iop != 0 {
                            self.asm.or_mi32(rg(DSP_REG_SR), v as i32);
                        } else {
                            self.asm.and_mi32(rg(DSP_REG_SR), (0xFF00 | v) as i32);
                        }
                    } else if ins.iop != 0 {
                        self.asm.or_mi32(rg(DSP_REG_SR), (v << 8) as i32);
                    } else {
                        self.asm.and_mi32(rg(DSP_REG_SR), ((v << 8) | 0xFF) as i32);
                    }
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
                            self.asm.mov_rr64(ARG0, Reg::R15);
                            self.asm.mov_ri32(ARG1, next);
                            self.call_fn(h_next as *const () as usize);
                            self.asm.test_rr64(Reg::Rax, Reg::Rax);
                            self.asm.jcc_abs(Cc::E, self.exit_code);
                            self.asm.jmp_r64(Reg::Rax);
                        }
                    }
                }
                Kind::Fallback => {
                    self.drop_accs();
                    self.asm.mov_rr64(ARG0, Reg::R15);
                    self.asm.mov_ri32(ARG1, ins.pc);
                    self.call_fn(h_fallback as *const () as usize);
                    self.exit_dyn();
                }
                Kind::Jmp => {
                    self.transfer(ins.target);
                }
                Kind::Jsr => {
                    let slow = self.new_label();
                    let on = self.new_label();
                    self.asm.mov_rm32(Reg::Rax, rg(DSP_REG_SP));
                    self.asm.mov_rr32(Reg::Rcx, Reg::Rax);
                    self.asm.and_ri32(Reg::Rcx, 15);
                    self.asm.cmp_ri32(Reg::Rcx, 15);
                    self.jcc(Cc::Ae, slow);
                    self.asm.inc_r32(Reg::Rax);
                    self.asm.mov_mr32(rg(DSP_REG_SP), Reg::Rax);
                    self.asm.movzx_r32_m16(Reg::Rdx, Mem::disp(Reg::Rbx, roff(DSP_REG_SR)));
                    self.asm.mov_mi32(Mem::sib(Reg::Rbx, Reg::Rcx, 4, OFF_SSH + 4), next & 0xFFFF);
                    self.asm.mov_mr32(Mem::sib(Reg::Rbx, Reg::Rcx, 4, OFF_SSL + 4), Reg::Rdx);
                    self.asm.mov_mi32(rg(DSP_REG_SSH), next & 0xFFFF);
                    self.asm.mov_mr32(rg(DSP_REG_SSL), Reg::Rdx);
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
                    self.asm.mov_rm32(Reg::Rax, rg(DSP_REG_SP));
                    self.asm.mov_rr32(Reg::Rcx, Reg::Rax);
                    self.asm.and_ri32(Reg::Rcx, 15);
                    self.jcc(Cc::E, slow);
                    self.asm.mov_rm32(Reg::Rdx, rg(DSP_REG_SSH));
                    self.asm.test_mi32(rg(DSP_REG_SR), SR_LF);
                    self.jcc(Cc::E, nolf);
                    self.asm.mov_rm32(Reg::Rsi, rg(DSP_REG_LA));
                    self.asm.inc_r32(Reg::Rsi);
                    self.asm.cmp_rr32(Reg::Rsi, Reg::Rdx);
                    self.jcc(Cc::E, slow);
                    self.bind(nolf);
                    self.asm.dec_r32(Reg::Rax);
                    self.asm.mov_mr32(rg(DSP_REG_SP), Reg::Rax);
                    self.asm.mov_rm32(Reg::Rsi, Mem::sib(Reg::Rbx, Reg::Rcx, 4, OFF_SSH - 4));
                    self.asm.mov_mr32(rg(DSP_REG_SSH), Reg::Rsi);
                    self.asm.mov_rm32(Reg::Rsi, Mem::sib(Reg::Rbx, Reg::Rcx, 4, OFF_SSL - 4));
                    self.asm.mov_mr32(rg(DSP_REG_SSL), Reg::Rsi);
                    self.warm_up();
                    self.asm.cmp_ri32(Reg::Rdx, DSP_PRAM_SIZE as i32);
                    self.jcc(Cc::Ae, miss);
                    self.asm.mov_ri64(Reg::Rax, self.warm_table[self.mode].as_ptr() as u64);
                    self.asm.mov_rm64(Reg::Rax, Mem::sib(Reg::Rax, Reg::Rdx, 8, 0));
                    self.asm.test_rr64(Reg::Rax, Reg::Rax);
                    self.jcc(Cc::E, miss);
                    self.asm.jmp_r64(Reg::Rax);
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
                            self.asm.mov_ri32(Reg::Rcx, pv.ix << 8);
                            self.asm.movsxd(Reg::Rcx, Reg::Rcx);
                            self.asm.shl_ri64(Reg::Rcx, 24);
                        } else {
                            self.asm.mov_ri32(Reg::Rcx, pv.ix);
                            self.asm.shl_ri64(Reg::Rcx, 32);
                        }
                        self.asm.cmp_rr64(t, Reg::Rcx);
                        self.jcc(cc_host(ins.cc).expect("fused Jcc has host condition"), taken);
                    } else if ins.fuse == 2 {
                        let t = self.use_acc(ins.fd);
                        self.asm.test_rr64(t, t);
                        self.jcc(cc_host(ins.cc).expect("fused Jcc has host condition"), taken);
                    } else {
                        self.jcc_dsp(ins.cc, taken);
                    }
                    self.transfer(next);
                    self.bind(taken);
                    self.transfer(ins.target);
                }
                Kind::BitBr => {
                    match ins.bmode {
                        1 => {
                            self.rd_static(ins.bspace, ins.baddr, Reg::R8);
                        }
                        2 => {
                            let mode = (ins.w >> 11) & 7;
                            let n = ((ins.w >> 8) & 7) as usize;
                            let _ = self.ea(mode, n, Reg::R10, 0);
                            self.rd(ins.bspace, Reg::R10, Reg::R8);
                        }
                        _ => {
                            self.src_reg(ins.breg, Reg::R8);
                        }
                    }
                    let taken = self.new_label();
                    self.asm.bt_ri32(Reg::R8, ins.bbit);
                    self.jcc(if ins.bset { Cc::B } else { Cc::Ae }, taken);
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
                    Deferred::ExitStub { lbl, acc, k_done, pc, check_lazy, dyn_exit } => {
                        self.bind(lbl);
                        self.flush_state(acc);
                        if self.n_ins - k_done != 0 {
                            self.asm.add_ri64(Reg::R14, self.n_ins - k_done);
                        }
                        if check_lazy && self.lazy_k >= 0 {
                            let skip = self.new_label();
                            self.asm.mov_rm32(Reg::Rsi, slot(5));
                            self.asm.test_rr32(Reg::Rsi, Reg::Rsi);
                            self.jcc(Cc::Ns, skip);
                            self.materialize();
                            self.bind(skip);
                        }
                        if let Some(target_pc) = pc {
                            self.asm.mov_mi32(Mem::disp(Reg::Rbx, OFF_PC), target_pc);
                        }
                        if dyn_exit {
                            self.exit_dyn();
                        } else {
                            self.asm.jmp_abs(self.exit_code);
                        }
                    }
                    Deferred::SetL { stub, back } => {
                        self.bind(stub);
                        self.asm.or_mi32(rg(DSP_REG_SR), i32::from(F_L));
                        self.jmp(back);
                    }
                    Deferred::UpdateRn { slow, done, n, kind } => {
                        self.bind(slow);
                        self.spill();
                        self.asm.mov_rr64(ARG0, Reg::Rbx);
                        self.asm.mov_ri32(ARG1, n as u32);
                        if kind <= 1 {
                            self.asm.mov_rm32(ARG2, rg(DSP_REG_N0 + n));
                            if kind == 0 {
                                self.asm.neg_r32(ARG2);
                            }
                        } else {
                            self.asm.mov_ri32(ARG2, if kind == 2 { (-1i32) as u32 } else { 1 });
                        }
                        self.call_fn(h_update_rn as *const () as usize);
                        self.unspill();
                        self.jmp(done);
                    }
                    Deferred::EaRnn { slow, done, n, dst } => {
                        self.bind(slow);
                        self.spill();
                        self.asm.mov_rr64(ARG0, Reg::Rbx);
                        self.asm.mov_ri32(ARG1, n as u32);
                        self.call_fn(h_ea_rnn as *const () as usize);
                        self.unspill_but(dst);
                        self.asm.mov_rr32(dst, Reg::Rax);
                        self.jmp(done);
                    }
                    Deferred::RdSlow { slow, done, space, addr, dst } => {
                        self.bind(slow);
                        if space == DSP_SPACE_X {
                            let call = self.new_label();
                            let hi = self.new_label();
                            self.asm.lea(Reg::Rax, Mem::disp(addr, -(DSP_MIXBUFFER_BASE as i32)));
                            self.asm.cmp_ri32(Reg::Rax, DSP_MIXBUFFER_SIZE as i32);
                            self.jcc(Cc::Ae, hi);
                            self.asm.mov_rm32(dst, Mem::sib(Reg::Rbx, Reg::Rax, 4, OFF_MIX));
                            self.jmp(done);
                            self.bind(hi);
                            self.asm.lea(Reg::Rax, Mem::disp(addr, -(DSP_MIXBUFFER_ALIAS as i32)));
                            self.asm.cmp_ri32(Reg::Rax, DSP_MIXBUFFER_SIZE as i32);
                            self.jcc(Cc::Ae, call);
                            self.asm.mov_rm32(dst, Mem::sib(Reg::Rbx, Reg::Rax, 4, OFF_MIX));
                            self.jmp(done);
                            self.bind(call);
                        }
                        self.spill();
                        self.asm
                            .mov_rr64(ARG0, if space == DSP_SPACE_X { Reg::R15 } else { Reg::Rbx });
                        self.asm.mov_rr32(ARG1, addr);
                        self.call_fn(if space == DSP_SPACE_X {
                            h_read_x as *const () as usize
                        } else {
                            h_read_y as *const () as usize
                        });
                        self.unspill_but(dst);
                        self.asm.mov_rr32(dst, Reg::Rax);
                        self.jmp(done);
                    }
                    Deferred::WrSlow { slow, done, space, addr, val, exit_after } => {
                        self.bind(slow);
                        if space == DSP_SPACE_X {
                            let call = self.new_label();
                            let hi = self.new_label();
                            self.asm.lea(Reg::Rax, Mem::disp(addr, -(DSP_MIXBUFFER_BASE as i32)));
                            self.asm.cmp_ri32(Reg::Rax, DSP_MIXBUFFER_SIZE as i32);
                            self.jcc(Cc::Ae, hi);
                            self.asm.mov_mr32(Mem::sib(Reg::Rbx, Reg::Rax, 4, OFF_MIX), val);
                            self.jmp(done);
                            self.bind(hi);
                            self.asm.lea(Reg::Rax, Mem::disp(addr, -(DSP_MIXBUFFER_ALIAS as i32)));
                            self.asm.cmp_ri32(Reg::Rax, DSP_MIXBUFFER_SIZE as i32);
                            self.jcc(Cc::Ae, call);
                            self.asm.mov_mr32(Mem::sib(Reg::Rbx, Reg::Rax, 4, OFF_MIX), val);
                            self.jmp(done);
                            self.bind(call);
                            self.spill();
                            self.asm.mov_rr64(ARG0, Reg::R15);
                            self.asm.mov_rr32(ARG1, addr);
                            self.asm.mov_rr32(ARG2, val);
                            self.call_fn(h_write_x as *const () as usize);
                            self.unspill();
                            if let Some(ex) = exit_after {
                                self.asm.test_rr8(Reg::Rax, Reg::Rax);
                                self.jcc(Cc::Ne, ex);
                            }
                            self.jmp(done);
                        } else {
                            self.spill();
                            self.asm.mov_rr64(ARG0, Reg::Rbx);
                            self.asm.mov_rr32(ARG1, addr);
                            self.asm.mov_rr32(ARG2, val);
                            self.call_fn(h_write_y as *const () as usize);
                            self.unspill();
                            self.jmp(done);
                        }
                    }
                    Deferred::SBit { slow, back, acc_reg, bit } => {
                        self.bind(slow);
                        self.asm.mov_rr64(Reg::Rax, acc_reg);
                        self.asm.mov_rr64(Reg::Rdx, Reg::Rax);
                        self.asm.shl_ri64(Reg::Rdx, 1);
                        self.asm.xor_rr64(Reg::Rax, Reg::Rdx);
                        self.asm.bt_ri64(Reg::Rax, bit);
                        self.jcc(Cc::Ae, back);
                        self.asm.or_mi32(rg(DSP_REG_SR), 0x80);
                        self.jmp(back);
                    }
                    Deferred::Accu24Sat { sat, done, acc_reg, dst, ly } => {
                        self.bind(sat);
                        let neg = self.new_label();
                        self.asm.or_mi32(rg(DSP_REG_SR), i32::from(F_L));
                        self.asm.test_rr64(acc_reg, acc_reg);
                        self.jcc(Cc::S, neg);
                        self.asm.mov_ri32(dst, 0x007F_FFFF);
                        if let Some(lo_reg) = ly {
                            self.asm.mov_ri32(lo_reg, 0x00FF_FFFF);
                        }
                        self.jmp(done);
                        self.bind(neg);
                        self.asm.mov_ri32(dst, 0x0080_0000);
                        if let Some(lo_reg) = ly {
                            self.asm.mov_ri32(lo_reg, 0);
                        }
                        self.jmp(done);
                    }
                    Deferred::SmSat { slow, back, acc_reg, rounded, w } => {
                        self.bind(slow);
                        let neg = self.new_label();
                        let set = self.new_label();
                        self.asm.mov_rr64(Reg::Rax, acc_reg);
                        self.asm.shr_ri64(Reg::Rax, 55);
                        self.asm.mov_rr32(Reg::Rdx, Reg::Rax);
                        self.asm.shr_ri32(Reg::Rdx, 6);
                        self.asm.and_ri32(Reg::Rdx, 4);
                        self.asm.and_ri32(Reg::Rax, 3);
                        self.asm.or_rr32(Reg::Rax, Reg::Rdx);
                        self.asm.test_rr32(Reg::Rax, Reg::Rax);
                        self.jcc(Cc::E, back);
                        self.asm.cmp_ri32(Reg::Rax, 7);
                        self.jcc(Cc::E, back);
                        self.asm.bt_ri64(acc_reg, 63);
                        self.jcc(Cc::B, neg);
                        self.asm.mov_ri64(
                            acc_reg,
                            if rounded { 0x007F_FFFF_0000_0000 } else { 0x007F_FFFF_FFFF_FF00 },
                        );
                        self.jmp(set);
                        self.bind(neg);
                        self.asm.mov_ri64(acc_reg, 0xFF80_0000_0000_0000);
                        self.bind(set);
                        if (w & F_V) != 0 {
                            self.asm.or_ri32(Reg::Rsi, i32::from(F_V));
                        }
                        self.asm.or_mi32(rg(DSP_REG_SR), i32::from(F_L));
                        self.jmp(back);
                    }
                    Deferred::DoImmSlow { slow, on, bad, la, lc, next } => {
                        self.bind(slow);
                        self.asm.mov_rr64(ARG0, Reg::R15);
                        self.asm.mov_ri32(ARG1, la);
                        self.asm.mov_ri32(ARG2, lc);
                        self.asm.mov_ri32(ARG3, next);
                        self.call_fn(h_do as *const () as usize);
                        self.asm.test_rr8(Reg::Rax, Reg::Rax);
                        self.jcc(Cc::Ne, on);
                        self.jmp(bad);
                    }
                    Deferred::JsrSlow { slow, on, acc, next, target } => {
                        self.bind(slow);
                        self.asm.mov_rr64(ARG0, Reg::R15);
                        self.asm.mov_ri32(ARG1, next);
                        self.call_fn(h_push as *const () as usize);
                        self.asm.test_rr8(Reg::Rax, Reg::Rax);
                        self.jcc(Cc::Ne, on);
                        self.flush_state(acc);
                        self.asm.mov_mi32(Mem::disp(Reg::Rbx, OFF_PC), target);
                        self.asm.jmp_abs(self.exit_code);
                    }
                    Deferred::RtsSlow { slow, miss, acc } => {
                        self.bind(miss);
                        self.acc_store(0);
                        self.acc_store(1);
                        self.asm.mov_mr32(Mem::disp(Reg::Rbx, OFF_PC), Reg::Rdx);
                        self.exit_dyn();
                        self.bind(slow);
                        self.flush_state(acc);
                        self.asm.mov_rr64(ARG0, Reg::R15);
                        self.call_fn(h_rts as *const () as usize);
                        self.exit_dyn();
                    }
                    Deferred::AfterExit { ex, acc, k_done, next } => {
                        self.bind(ex);
                        self.flush_state(acc);
                        if self.n_ins - k_done != 0 {
                            self.asm.add_ri64(Reg::R14, self.n_ins - k_done);
                        }
                        self.asm.mov_mi32(Mem::disp(Reg::Rbx, OFF_PC), next);
                        self.asm.mov_rr64(ARG0, Reg::R15);
                        self.call_fn(h_loop_check as *const () as usize);
                        self.asm.jmp_abs(self.exit_code);
                    }
                }
            }
        }
    }

    // ---- RecInner Methods ----

    impl RecInner {
        pub fn new(pram_gen: u32, pram: &[u32]) -> Option<Self> {
            let _ = tkinds();
            // SAFETY: Allocates an 8 MiB RWX JIT arena; freed in `Drop`.
            let buf = unsafe { alloc_exec(BUF_SIZE) };
            if buf.is_null() {
                log::warn!(
                    target: "apu",
                    "dsp: no executable memory for the DSP recompiler; using interpreter"
                );
                return None;
            }

            let mut asm = Asm::with_capacity(4096);
            asm.reset(buf as usize);
            // Trampoline: enter(core, code, budget, ctx) -> budget left.
            asm.push(Reg::Rbx);
            asm.push(Reg::Rbp);
            asm.push(Reg::Rsi);
            asm.push(Reg::Rdi);
            asm.push(Reg::R12);
            asm.push(Reg::R13);
            asm.push(Reg::R14);
            asm.push(Reg::R15);
            asm.sub_ri64(Reg::Rsp, 88);
            asm.mov_rr64(Reg::Rbx, ARG0);
            asm.mov_rr64(Reg::R14, ARG2);
            asm.mov_rr64(Reg::R15, ARG3);
            asm.mov_mi64(slot(5), 0);
            asm.jmp_r64(ARG1);

            let exit_off = asm.pos();
            asm.mov_rr64(Reg::Rax, Reg::R14);
            asm.add_ri64(Reg::Rsp, 88);
            asm.pop(Reg::R15);
            asm.pop(Reg::R14);
            asm.pop(Reg::R13);
            asm.pop(Reg::R12);
            asm.pop(Reg::Rdi);
            asm.pop(Reg::Rsi);
            asm.pop(Reg::Rbp);
            asm.pop(Reg::Rbx);
            asm.ret();

            let tramp = asm.bytes();
            let code_base = tramp.len() + 16;
            // SAFETY: `tramp.len() <= BUF_SIZE` and `buf` is freshly allocated RWX memory.
            unsafe {
                ptr::copy_nonoverlapping(tramp.as_ptr(), buf, tramp.len());
            }
            // SAFETY: `buf` begins with the valid `EnterFn` trampoline just emitted above.
            let enter: EnterFn = unsafe { std::mem::transmute::<*mut u8, EnterFn>(buf) };

            let mut rec = Self {
                buf,
                used: code_base,
                size: BUF_SIZE,
                entry: Box::new([[ptr::null_mut(); DSP_PRAM_SIZE]; 8]),
                warm: Box::new([[ptr::null_mut(); DSP_PRAM_SIZE]; 8]),
                la_cand: Box::new([0u8; 0x10000]),
                la_start: Box::new([0u32; 0x10000]),
                gen_id: pram_gen,
                ctx: Ctx::new(),
                enter: Some(enter),
                exit_code: (buf as usize) + exit_off,
                code_base,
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
            !self.broken && !self.buf.is_null() && self.enter.is_some()
        }

        pub(crate) fn set_test_mode(
            &mut self,
            max_block: usize,
            step_mode: bool,
            exact_budget: bool,
        ) {
            self.max_block = max_block;
            self.step_mode = step_mode;
            self.exact_budget = exact_budget;
        }

        pub(crate) fn reset(&mut self, pram_gen: u32, pram: &[u32]) {
            self.used = self.code_base;
            for mode in self.entry.iter_mut() {
                mode.fill(ptr::null_mut());
            }
            for mode in self.warm.iter_mut() {
                mode.fill(ptr::null_mut());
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
            if (sr & SR_LF) != 0
                && self.la_cand[(core.registers[DSP_REG_LA] & 0xFFFF) as usize] == 0
            {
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

        fn compile(&mut self, core: &DspCore, pc0: u32, mode: usize) -> *mut u8 {
            if (pc0 as usize) >= DSP_PRAM_SIZE {
                return ptr::null_mut();
            }
            let existing = self.entry[mode][pc0 as usize];
            if !existing.is_null() {
                return existing;
            }
            let cap = compile_cap_ns();
            if !self.step_mode && !self.exact_budget && cap != 0 && self.run_compile_ns >= cap {
                return ptr::null_mut();
            }
            let t0 = Instant::now();
            if self.size - self.used < 64 * 1024 {
                self.reset(core.pram_gen, &core.pram);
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
            if v.len() >= 2
                && v[v.len() - 1].kind == Kind::Jcc
                && (mode & 4) == 0
                && (mode & 3) != 3
            {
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
                    live =
                        self.flow_edge(core, lnext, 0, 0) | self.flow_edge(core, last.target, 0, 0);
                }
            }
            for ins in v.iter_mut().rev() {
                ins.live = live;
                live = (live & !ins.fw) | ins.fr;
            }

            let mut backedge = ends_at_la;
            for ins in &v {
                if ins.term
                    && ins.target == pc0
                    && ins.kind != Kind::Rts
                    && ins.kind != Kind::Fallback
                {
                    backedge = true;
                }
            }

            // Check if a loop's last CCR write can be deferred to loop exit.
            let mut lazy_k: i32 = -1;
            if backedge {
                let mut last_fw: i32 = -1;
                for (i, ins) in v.iter().enumerate() {
                    if ins.fw != 0 {
                        last_fw = i as i32;
                    }
                }
                let mut ok = last_fw >= 0
                    && lazy_capable(&v[last_fw as usize])
                    && (v[last_fw as usize].live & v[last_fw as usize].fw) != 0;
                if ok {
                    for ins in &v[(last_fw as usize) + 1..] {
                        if ins.fr != 0 {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    let mut lb = 0u8;
                    for ins in v.iter().rev() {
                        lb = (lb & !ins.fw) | ins.fr;
                    }
                    if (lb & v[last_fw as usize].fw) == 0 {
                        lazy_k = last_fw;
                    }
                }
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

            let base_addr = (self.buf as usize) + self.used;
            self.asm_scratch.reset(base_addr);

            let warm_off;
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
                g.lazy_k = lazy_k;
                g.inner_ok = inner_ok;

                // Cold entry loads A and B into r12/r13; warm entry expects them already loaded.
                for i in 0..2 {
                    g.acc_load(i);
                    g.acc[i] = AccState::Dirty;
                }
                warm_off = g.asm.pos();
                g.bind(g.loop_head);

                g.asm.sub_ri64(Reg::R14, g.n_ins);
                g.jcc(Cc::L, g.head_stub);
                g.deferred.push(Deferred::ExitStub {
                    lbl: g.head_stub,
                    acc: g.acc,
                    k_done: 0,
                    pc: Some(pc0),
                    check_lazy: true,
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
                    g.asm.sub_ri64(Reg::R14, g.n_ins);
                    g.jcc(Cc::L, g.head_stub);
                    g.acc = [AccState::Dirty, AccState::Dirty];
                    g.lazy_pending = false;
                    for (i, ins) in v.iter().enumerate() {
                        g.k = i as i32;
                        g.emit_ins(ins, &v, i);
                    }
                    g.warm_up();
                    g.asm.dec_m32(rg(DSP_REG_LC));
                    g.jcc(Cc::Ne, g.inner_head);
                    g.jmp(g.inner_end);
                }

                g.emit_deferred();
            }

            let emitted = self.asm_scratch.bytes();
            let elapsed = t0.elapsed().as_nanos() as u64;
            self.run_compile_ns = self.run_compile_ns.saturating_add(elapsed);

            if self.used + emitted.len() > self.size {
                return ptr::null_mut();
            }
            // SAFETY: `self.used + emitted.len() <= self.size` within our RWX allocation.
            let start_ptr = unsafe {
                let dst = self.buf.add(self.used);
                ptr::copy_nonoverlapping(emitted.as_ptr(), dst, emitted.len());
                dst
            };
            // SAFETY: `warm_off <= emitted.len()` within the block just copied.
            let warm_ptr = unsafe { start_ptr.add(warm_off) };
            self.used += emitted.len();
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
            if self.broken || self.buf.is_null() {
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

                        // SAFETY: `code` is a valid compiled block in our RWX arena and `ctx`
                        // points to live `self`, `core`, and `periph_ptr` for this call.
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

    // ---- Differential Self-Test & Manual Verification Suite ----
}

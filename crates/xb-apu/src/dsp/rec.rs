//! x86-64 JIT recompiler for the Motorola DSP56300 core.
//!
//! Compiles sequences of DSP56300 instructions into native x86-64 machine code operating directly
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

#[cfg(not(all(target_arch = "x86_64", any(unix, windows), feature = "dsp-recompiler")))]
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
    use std::mem::offset_of;
    use std::ptr;
    use std::sync::OnceLock;
    use std::time::Instant;

    use super::super::cpu::{DspCore, DspPeriph, OPCACHE_EMPTY, OPCACHE_UNDEFINED};
    use super::super::emu;
    use super::super::regs::{
        DSP_INTERRUPT_NONE, DSP_MIXBUFFER_ALIAS, DSP_MIXBUFFER_BASE, DSP_MIXBUFFER_SIZE,
        DSP_PERIPH_BASE, DSP_PRAM_SIZE, DSP_REG_A, DSP_REG_A0, DSP_REG_A1, DSP_REG_A2, DSP_REG_B,
        DSP_REG_B0, DSP_REG_B1, DSP_REG_B2, DSP_REG_LA, DSP_REG_LC, DSP_REG_LCSAVE, DSP_REG_M0,
        DSP_REG_MAX, DSP_REG_N0, DSP_REG_OMR, DSP_REG_R0, DSP_REG_SP, DSP_REG_SR, DSP_REG_SSH,
        DSP_REG_SSL, DSP_REG_X0, DSP_REG_X1, DSP_REG_Y0, DSP_REG_Y1, DSP_SPACE_X, DSP_SPACE_Y,
        DSP_SR_LF, DSP_SR_S0, DSP_SR_SM_BIT, DSP_SR_T, DSP_XRAM_SIZE, DSP_YRAM_SIZE,
        REGISTERS_MASK,
    };
    use super::super::x64::{Asm, Cc, Mem, Reg};

    pub const HAS_RECOMPILER: bool = true;

    /// Checks `XBASED_DSP_REC` once; enabled by default unless set to `"0"`.
    pub fn rec_enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var("XBASED_DSP_REC").map(|v| v != "0").unwrap_or(true))
    }

    /// Compile-time cap per GP frame in nanoseconds (`XBASED_DSP_COMPILE_CAP_US`, default 250 us).
    fn compile_cap_ns() -> u64 {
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

    const F_C: u8 = 1;
    const F_V: u8 = 2;
    const F_Z: u8 = 4;
    const F_N: u8 = 8;
    const F_U: u8 = 0x10;
    const F_E: u8 = 0x20;
    const F_L: u8 = 0x40;
    const F_ALL: u8 = 0x3F;

    const SR_LF: u32 = 1 << DSP_SR_LF;
    const SR_GUARD: u32 = 1 << DSP_SR_T;

    const OFF_PC: i32 = offset_of!(DspCore, pc) as i32;
    const OFF_XRAM: i32 = offset_of!(DspCore, xram) as i32;
    const OFF_YRAM: i32 = offset_of!(DspCore, yram) as i32;
    const OFF_MIX: i32 = offset_of!(DspCore, mixbuffer) as i32;
    const OFF_SSH: i32 = offset_of!(DspCore, stack) as i32;
    const OFF_SSL: i32 = (offset_of!(DspCore, stack) + 16 * 4) as i32;

    #[inline]
    const fn roff(idx: usize) -> i32 {
        (offset_of!(DspCore, registers) + 4 * idx) as i32
    }

    #[inline]
    const fn rg(idx: usize) -> Mem {
        Mem::disp(Reg::Rbx, roff(idx))
    }

    #[inline]
    const fn slot(i: i32) -> Mem {
        Mem::disp(Reg::Rsp, 32 + 8 * i)
    }

    #[inline]
    fn scale_of(sr: u32) -> usize {
        ((sr >> DSP_SR_S0) & 3) as usize
    }

    /// Block specialization mode: bits 1:0 = `S1:S0`, bit 2 = `SM`.
    #[inline]
    fn mode_of(core: &DspCore) -> usize {
        scale_of(core.registers[DSP_REG_SR]) | (((core.sr_ext >> 18) & 4) as usize)
    }

    #[inline]
    const fn is_periph_x(addr: u32) -> bool {
        addr >= DSP_PERIPH_BASE
    }

    #[inline]
    const fn sext(bits: u32, v: u32) -> i32 {
        let s = 32 - bits;
        ((v << s) as i32) >> s
    }

    // ---- Shared Runtime Context (r15) ----

    /// Trampoline entry signature: `enter(core, code, budget, ctx) -> budget_left`.
    type EnterFn = unsafe extern "C" fn(*mut DspCore, *const u8, i64, *mut Ctx) -> i64;

    /// State shared between JIT code and Rust `extern "C"` helpers via register `r15`.
    #[repr(C)]
    struct Ctx {
        rec: *mut RecInner,
        core: *mut DspCore,
        /// Points to a stack-local `*mut dyn DspPeriph` fat pointer during `RecInner::run`.
        periph_slot: *mut (),
        patch_site: *mut u8,
        native_irq: i32,
        /// Precomputed E, U, and N flags by scaling mode (`0..4`) and `(val >> 53)` (`0..2048`).
        eun: [[u8; 2048]; 4],
    }

    const OFF_EUN: i32 = offset_of!(Ctx, eun) as i32;

    impl Ctx {
        fn new() -> Self {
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
        unsafe fn periph_from_slot<'a>(periph_slot: *mut ()) -> &'a mut dyn DspPeriph {
            // SAFETY: Caller guarantees `periph_slot` points to a valid live fat pointer.
            unsafe {
                let fat_ptr = *(periph_slot.cast::<*mut dyn DspPeriph>());
                &mut *fat_ptr
            }
        }
    }

    // ---- Template / Opcode Classification ----

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum TKind {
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

    fn tkinds() -> &'static [TKind] {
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

    fn tkind_of(w: u32) -> TKind {
        let idx = emu::lookup_opcode(w);
        if idx == OPCACHE_UNDEFINED { TKind::None } else { tkinds()[idx as usize] }
    }

    #[inline]
    fn pword(core: &DspCore, addr: u32) -> u32 {
        if (addr as usize) < DSP_PRAM_SIZE { core.pram[addr as usize] } else { 0 }
    }

    /// CCR bits written by a parallel ALU opcode (`0xFF` = fallback to interpreter).
    const fn alu_writes(op: u32) -> u8 {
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

    fn pm_pure(w: u32, w2: u32) -> bool {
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

    const fn pm_len(w: u32) -> u32 {
        let t = (w >> 20) & 0xF;
        let has_ea = t == 0 || t == 1 || (t >= 4 && t <= 7 && (w & (1 << 14)) != 0);
        if has_ea && ((w >> 11) & 7) == 6 { 2 } else { 1 }
    }

    const fn cc_reads(cc: u32) -> u8 {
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

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Kind {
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
    struct Ins {
        kind: Kind,
        pc: u32,
        w: u32,
        w2: u32,
        len: u32,
        term: bool,
        target: u32,
        cc: u32,
        space: u32,
        bset: bool,
        bmode: u8,
        bbit: u8,
        breg: usize,
        bspace: u32,
        baddr: u32,
        preg: i32,
        iw: u32,
        iw2: u32,
        count: u32,
        ix: u32,
        id: usize,
        iop: u8,
        isext: bool,
        fr: u8,
        fw: u8,
        live: u8,
        fuse: u8,
        fd: usize,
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

    const fn lazy_alu(op: u32) -> bool {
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

    fn lazy_capable(ins: &Ins) -> bool {
        match ins.kind {
            Kind::Pm => lazy_alu(ins.w & 0xFF),
            Kind::Rep => lazy_alu(ins.iw & 0xFF),
            Kind::AluImm => ins.iop <= 2,
            Kind::ShiftImm => true,
            _ => false,
        }
    }

    fn pm_alu_only(ins: &Ins) -> bool {
        ins.kind == Kind::Pm && (ins.w & 0x00FF_FF00) == 0x0020_0000
    }

    const fn pm_is_cmp(op: u32) -> bool {
        op == 0x05 || op == 0x0D || (op >= 0x40 && op < 0x80 && (op & 7) == 5)
    }

    fn fuse_of(prev: &Ins, cc: u32) -> (u8, usize) {
        if cc_host(cc).is_none() {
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

    fn decode(core: &DspCore, pc: u32, la_cand: &[u8; 0x10000], step_mode: bool) -> Ins {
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
                            DSP_REG_A0
                                | DSP_REG_A1
                                | DSP_REG_A2
                                | DSP_REG_B0
                                | DSP_REG_B1
                                | DSP_REG_B2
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
                ins.fw =
                    if ins.iop <= 2 { F_E | F_U | F_N | F_Z | F_V | F_C } else { F_N | F_Z | F_V };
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
                ins.target = if t == TKind::DoImm {
                    ins.w2 & 0xFFFF
                } else {
                    pc.wrapping_add(ins.w2) & 0xFFFF
                };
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

    // ---- Main Recompiler State ----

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
            let rec = &*(*ctx).rec;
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
            let rec = &*(*ctx).rec;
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
            let rec = &*(*ctx).rec;
            u8::from(rec.clean(core, periph) && mode_of(core) == (mode as usize))
        }
    }

    unsafe fn lookup_code(ctx: *mut Ctx) -> *mut u8 {
        // SAFETY: `ctx`, `rec`, `core`, and `periph_slot` are valid during `RecInner::run`.
        unsafe {
            let core = &*(*ctx).core;
            let periph = Ctx::periph_from_slot((*ctx).periph_slot);
            let rec = &mut *(*ctx).rec;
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
                let rec = &*x.rec;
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

        fn reset(&mut self, pram_gen: u32, pram: &[u32]) {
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
                        self.ctx.rec = rec_ptr;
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

    fn run_interp(
        core: &mut DspCore,
        save_cycles: &mut i32,
        cycles: i32,
        periph: &mut dyn DspPeriph,
    ) {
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
                        0x01_2480
                            | (u32::from(ss != 0) << 8)
                            | (u32::from(ss == 2) << 6)
                            | g.below(64)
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
            outputs: &[
                (M_A2, 0, M8),
                (M_A1, 0x7F_FFFF, M24),
                (M_A0, 0, M24),
                (M_SR, FV | FL, FV | FL),
            ],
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
                    rec.max_block = 1;
                    rec.step_mode = true;
                    rec.reset(jit_core.pram_gen, &jit_core.pram);
                    rec.run(&mut jit_core, &mut save_cycles, 1, &mut periph);
                    rec.max_block = 64;
                    rec.step_mode = false;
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

        rec.max_block = 1;
        rec.step_mode = true;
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
        rec.max_block = 64;
        rec.step_mode = false;
        rec.reset(jit_core.pram_gen, &jit_core.pram);

        let mut mb = 2usize;
        while mb <= 64 {
            rec.max_block = mb;
            rec.exact_budget = true;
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
        rec.exact_budget = false;
        rec.max_block = 64;
    }

    pub fn rec_selftest(programs: u32, seed: u32) -> Option<u32> {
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
                .expect("RWX allocation should succeed on x86-64 test host");
            assert_eq!(manual_tests(&mut rec), 0);
        }

        #[test]
        fn differential_selftest_300_programs_zero_diffs() {
            assert_eq!(rec_selftest(300, 1), Some(0));
        }
    }
}

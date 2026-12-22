//! AArch64 code for a block, and what that code calls.
//!
//! # The code
//!
//! A compiled block is a C function `fn(cpu, ops) -> status`. It keeps the
//! CPU in `x19` and the block's compiled instructions ([`Uop`]) in `x20`;
//! the guest's registers and flags stay in the [`InterpCpu`], read and
//! written at their field offsets. Per instruction it emits one of:
//!
//! * **Host instructions** for the forms title code is made of: 8-, 16-
//!   and 32-bit moves, `MOVZX`/`MOVSX`, `LEA`, `ADD`/`SUB`/`AND`/`OR`/
//!   `XOR`/`CMP`/`TEST` (on memory too: load, store and flags in place),
//!   `ADC`/`SBB`, `INC`/`DEC`, `CDQ`, shifts by a constant and `IMUL`, with
//!   the arithmetic flags recorded lazily exactly as
//!   [`Flags::lazy`](crate::flags::Flags::lazy) records them, pushes and
//!   pops, and the block's final jump, call, return or conditional jump.
//! * **NEON instructions** for the MMX forms ([`Gen::mmx`]), which keep
//!   their registers in place in the x87 registers' exact 80-bit fields,
//!   and **double-precision instructions** for the common x87 forms
//!   ([`Gen::x87`]): loads, stores, arithmetic, compares and the stack, on
//!   the registers' doubles. What is rare (an empty or full register, a
//!   divisor of zero, a NaN out of numbers) is the interpreter's.
//! * **NEON instructions for SSE** ([`Gen::sse`]): moves, shuffles, bitwise
//!   operations and single-precision arithmetic on the XMM registers, with
//!   `simd`'s NaN rules and MXCSR's FTZ applied lane by lane after the
//!   host's operation.
//! * **A loop for `MOVS` and `STOS`**, with or without `REP`
//!   ([`Gen::string`]): the elements whose accesses are made in place, up
//!   to [`STRING_RUN`] at a time; the handler takes the rest.
//! * **A memory access** for those forms' memory operands. The common case
//!   is made in place with the checks `Mem` makes: the access lies in one
//!   page, the page-table entry allows it and is not a device's, the
//!   physical page is in RAM, write tracking has not restricted it and, for
//!   a store, no decoded code is on it. Anything else calls a helper
//!   ([`h_load`], [`h_store`]), which is the interpreter's own `load` and
//!   `store`: faults, device registers and self-modifying code are theirs.
//! * **A call to the instruction's handler** ([`h_uop`]) for everything
//!   else. The generator therefore never lacks an instruction the
//!   interpreter has.
//!
//! # From block to block
//!
//! A block that runs to its end stores `eip` and branches to the
//! dispatcher, one routine at the start of the code buffer
//! ([`dispatcher`]). It does in host code what the run loop does between
//! blocks: it leaves for the run loop if the CPU was kicked, if `eip` is in
//! the trap range or if write tracking has a restriction the thread has not
//! acknowledged; it then finds `eip`'s block in the cache's
//! [`Link`](crate::cache::Link)s and, when the block is compiled and its
//! page-table entries still hold, records its index and branches into its
//! code past the prologue (the frame is the same for every block). Anything
//! else returns 0 to the run loop, which carries on as for one block.
//!
//! # Leaving the code
//!
//! The function returns 0 when a block ran to its end, with `eip` stored.
//! A helper that cannot simply continue returns a status the code passes
//! straight back: [`STOPPED`] with the instruction's index when the
//! instruction ended in anything but "next" (a fault, an exit, a jump taken
//! by a handler), its result left for [`State::take_step`]; or [`ENDED`]
//! when a store changed code and the block must not go on, with `eip`
//! stored past the instruction. Host instructions change guest state only
//! after their helpers have succeeded, so a stopped instruction has changed
//! nothing and the run loop treats it as it treats the interpreter's.
//!
//! # Safety
//!
//! Generated code is entered only through [`run`], which holds exclusive
//! borrows of the CPU and the bus for the call and hands the code raw
//! pointers to them. The helpers turn those pointers back into references;
//! nothing else touches either object until the code returns.
//!
//! The code reads the page table, the restriction and code-flag tables and
//! guest RAM through the addresses of `Mem::tables`, which outlive every
//! block (the cache and the code buffer belong to the same CPU as the
//! tables). It indexes them only with a guest page number (the page table
//! has an entry for every one) or a physical page it has compared with the
//! number of RAM pages. RAM is shared with other threads as it is for
//! `xb_mem::Ram`'s copies: no Rust reference to it exists.
#![expect(unsafe_code, reason = "runs generated code, which calls back with raw pointers")]

use std::collections::HashMap;
use std::mem::offset_of;
use std::ops::ControlFlow;
use std::ptr::NonNull;

use iced_x86::{Code as C, Mnemonic, OpKind, Register};
use xb_cpu::Bus;

use super::Compiled;
use super::a64::Asm;
use crate::cpu::{Flow, InterpCpu, Snap, Step, Stop};
use crate::fast::{ADD, AND, CMP, Ea, NONE, OR, SUB, TEST, Uop, XOR, ea_of, is_jcc, small_alu};
use crate::flags::{ARITH, Op};
use forge_jit_memory::CodeMemory;

/// Bytes of generated code kept before everything is dropped.
const CODE_BYTES: usize = 64 << 20;

/// Status: an instruction stopped (see the module docs).
const STOPPED: u64 = super::STOPPED << 32;
/// Status: the block ended early with `eip` stored.
const ENDED: u64 = 2 << 32;

/// Indices into [`State::helpers`].
const H_UOP: u32 = 0;
const H_LOAD: u32 = 1;
const H_STORE: u32 = 2;
const H_COND: u32 = 3;
const H_CF: u32 = 4;
const H_LOAD64: u32 = 5;
const H_STORE64: u32 = 6;
const H_FAPPLY: u32 = 7;

/// Registers holding [`State::chain`] for the dispatcher: the links, the
/// kick flag and the generation counter.
const LINKS: u32 = 25;
const KICK: u32 = 26;
const GENERATION: u32 = 27;

const _: () = assert!(crate::cache::FAST == 1 << 13, "the dispatcher masks with 0x1fff");
const _: () = assert!(size_of::<crate::cache::Link>() == 32, "the dispatcher indexes with lsl #5");

/// Where generated code finds what it uses in the [`InterpCpu`].
struct Off {
    gpr: u32,
    eip: u32,
    fs: u32,
    bits: u32,
    op: u32,
    size: u32,
    a: u32,
    b: u32,
    res: u32,
    helpers: u32,
    tables: u32,
    /// The x87 registers (`Fpu::st`), TOP and the tag bits.
    st: u32,
    top: u32,
    valid: u32,
    /// A 64-bit value a helper leaves for the code ([`State::tmp`]).
    tmp: u32,
    /// The x87 control and status words.
    fcw: u32,
    fsw: u32,
    /// The XMM registers and MXCSR.
    xmm: u32,
    mxcsr: u32,
    /// [`State::chain`], [`State::trap_lo`], [`State::trap_hi`],
    /// [`State::cur`], [`State::pending_link`] and `Mem::seen`.
    chain: u32,
    trap_lo: u32,
    trap_hi: u32,
    cur: u32,
    pending_link: u32,
    seen: u32,
}

impl Off {
    fn get() -> Self {
        let o = |n: usize| n as u32;
        Self {
            gpr: o(offset_of!(InterpCpu, gpr)),
            eip: o(offset_of!(InterpCpu, eip)),
            fs: o(offset_of!(InterpCpu, fs_base)),
            bits: o(offset_of!(InterpCpu, flags.bits)),
            op: o(offset_of!(InterpCpu, flags.op)),
            size: o(offset_of!(InterpCpu, flags.size)),
            a: o(offset_of!(InterpCpu, flags.a)),
            b: o(offset_of!(InterpCpu, flags.b)),
            res: o(offset_of!(InterpCpu, flags.res)),
            helpers: o(offset_of!(InterpCpu, jit.helpers)),
            tables: o(offset_of!(InterpCpu, jit.tables)),
            st: o(offset_of!(InterpCpu, fpu.st)),
            top: o(offset_of!(InterpCpu, fpu.top)),
            valid: o(offset_of!(InterpCpu, fpu.valid)),
            fcw: o(offset_of!(InterpCpu, fpu.fcw)),
            fsw: o(offset_of!(InterpCpu, fpu.fsw)),
            xmm: o(offset_of!(InterpCpu, xmm)),
            mxcsr: o(offset_of!(InterpCpu, mxcsr)),
            tmp: o(offset_of!(InterpCpu, jit.tmp)),
            chain: o(offset_of!(InterpCpu, jit.chain)),
            trap_lo: o(offset_of!(InterpCpu, jit.trap_lo)),
            trap_hi: o(offset_of!(InterpCpu, jit.trap_hi)),
            cur: o(offset_of!(InterpCpu, jit.cur)),
            pending_link: o(offset_of!(InterpCpu, jit.pending_link)),
            seen: o(offset_of!(InterpCpu, mem.seen)),
        }
    }

    /// Whether every offset fits the addressing forms the generator uses.
    fn fits(&self) -> bool {
        let word = |v: u32| v.is_multiple_of(4) && v < 16384;
        [self.gpr + 28, self.eip, self.fs, self.bits, self.size, self.a, self.b, self.res]
            .into_iter()
            .all(word)
            && self.op < 4096
            // Byte registers are reached with `ldrb`/`strb`.
            && self.gpr + 32 < 4096
            // The x87 registers' flags with `strb`, their words with `ldr x`.
            && self.st.is_multiple_of(8)
            && self.st + 8 * FPR < 4096
            && self.top.is_multiple_of(4)
            && self.top < 16384
            && self.valid < 4096
            && [self.fcw, self.fsw].into_iter().all(|v| v.is_multiple_of(2) && v < 8192)
            // The XMM registers' addresses with `add` (12-bit immediate).
            && self.xmm + 16 * 8 <= 4096
            && word(self.mxcsr)
            && [self.tmp, self.chain, self.trap_hi, self.seen]
                .into_iter()
                .all(|v| v.is_multiple_of(8) && v + 16 < 32768)
            && [self.trap_lo, self.cur, self.pending_link]
                .into_iter()
                .all(|v| v.is_multiple_of(4) && v < 16384)
            && [self.helpers, self.tables]
                .into_iter()
                .all(|v| v.is_multiple_of(8) && v + 64 < 32768)
    }
}

/// One patchable constant-target exit in generated code.
struct ExitSite {
    /// Address of the single `b` instruction in [`CodeMemory`].
    patch_addr: usize,
    /// Original `b slow_exit` word restored when the target is invalidated.
    slow_word: u32,
    /// Constant guest target EIP of this exit.
    target_eip: u32,
    /// Block index this site is currently patched to jump to, if any.
    linked_to: Option<u32>,
}

/// The code generator's part of an [`InterpCpu`].
pub(crate) struct State {
    buf: Option<CodeMemory>,
    off: Off,
    /// The bus of the [`run`] in progress.
    bus: Option<NonNull<dyn Bus>>,
    /// The result of the instruction generated code stopped at.
    step: Option<Step>,
    /// A panic a helper caught, for [`run`] to resume.
    panic: Option<Box<dyn std::any::Any + Send>>,
    /// The helpers' addresses, which generated code loads from here.
    helpers: [usize; 8],
    /// The value [`h_load64`] loaded.
    tmp: u64,
    /// For the dispatcher: the cache's link table, the kick flag and the
    /// write-tracking generation counter.
    chain: [usize; 3],
    /// The trap range, `[trap_lo, trap_hi)`, as the run loop has it.
    trap_lo: u32,
    trap_hi: u64,
    /// The index of the block whose code is running.
    cur: u32,
    /// 1-based exit site index left by an unpatched direct exit, or 0.
    pending_link: u32,
    /// The dispatcher's address, when there is a code buffer.
    dispatch: usize,
    /// The addresses of the page table, the restriction per physical page,
    /// RAM and the code flag per physical page (`Mem::tables`), which
    /// generated code loads from here on entry.
    tables: [usize; 4],
    /// Physical pages of RAM.
    pages: u32,
    /// All patchable direct-exit sites in the current code buffer.
    exits: Vec<ExitSite>,
    /// Incoming patched exit site indices per target block index.
    incoming: HashMap<u32, Vec<u32>>,
    /// Blocks run as host code, for the tests.
    runs: u64,
}

// SAFETY: `bus` is set and cleared inside one `run` call and dereferenced
// only by helpers that call makes; between calls it is `None`. The rest is
// `Send`.
unsafe impl Send for State {}

impl State {
    /// `tables` and `pages` are `Mem::tables` of the CPU this state is for.
    /// `chain` is what [`dispatcher`] reads: the cache's links, the kick
    /// flag and the generation counter, each at an address that lasts as
    /// long as the CPU.
    pub(crate) fn new(tables: [usize; 4], pages: u32, chain: [usize; 3]) -> Self {
        let off = Off::get();
        let buf = if off.fits() {
            match CodeMemory::new(CODE_BYTES) {
                Ok(buf) => Some(buf),
                Err(e) => {
                    log::warn!(target: "cpu", "interp: no memory for generated code ({e}): interpreting only");
                    None
                }
            }
        } else {
            log::warn!(target: "cpu", "interp: the CPU's layout does not fit the code generator: interpreting only");
            None
        };
        let mut state = Self {
            buf,
            off,
            bus: None,
            step: None,
            panic: None,
            helpers: [
                h_uop as *const () as usize,
                h_load as *const () as usize,
                h_store as *const () as usize,
                h_cond as *const () as usize,
                h_cf as *const () as usize,
                h_load64 as *const () as usize,
                h_store64 as *const () as usize,
                h_fapply as *const () as usize,
            ],
            tmp: 0,
            chain,
            trap_lo: 0,
            trap_hi: 0,
            cur: 0,
            pending_link: 0,
            dispatch: 0,
            tables,
            pages,
            exits: Vec::new(),
            incoming: HashMap::new(),
            runs: 0,
        };
        state.place_dispatcher();
        state
    }

    /// Puts the dispatcher at the start of the (empty) code buffer.
    fn place_dispatcher(&mut self) {
        let code = dispatcher(&self.off);
        self.dispatch =
            self.buf.as_mut().and_then(|b| b.push_words(&code)).map_or(0, |at| at as usize);
        if self.dispatch == 0 {
            self.buf = None;
        }
    }

    /// The trap range, as `InterpCpu::set_trap_range` sets it.
    pub(crate) fn set_trap(&mut self, trap: (u32, u64)) {
        if (self.trap_lo, self.trap_hi) != trap {
            self.unlink_all();
            (self.trap_lo, self.trap_hi) = trap;
        }
    }

    /// The block whose code ran last, for a status that stopped in it.
    pub(crate) fn current(&self) -> u32 {
        self.cur
    }

    /// Compiles a block: `Continue(Some(compiled))`, `Continue(None)` when
    /// this CPU generates no code, or `Break` when the code buffer is full
    /// (the caller drops every block and calls [`State::reset`]).
    pub(crate) fn compile<F: Fn(u32) -> Option<(u32, usize)>>(
        &mut self,
        block: u32,
        start: u32,
        ops: &[Uop],
        resolve: F,
    ) -> ControlFlow<(), Option<Compiled>> {
        let Some(buf) = &mut self.buf else {
            return ControlFlow::Continue(None);
        };
        let base = buf.next() as usize;
        let first_exit_id = self.exits.len() as u32;
        let trap = (self.trap_lo, self.trap_hi);
        let built = generate(
            ops,
            &self.off,
            self.pages,
            base,
            self.dispatch,
            block,
            start,
            ops.as_ptr() as usize,
            first_exit_id,
            trap,
            resolve,
        );
        match buf.push_words(&built.code) {
            Some(entry) => {
                debug_assert_eq!(entry as usize, base);
                for (k, site) in built.exits.into_iter().enumerate() {
                    let exit_id = first_exit_id + k as u32;
                    if let Some(target_bi) = site.linked_to {
                        self.incoming.entry(target_bi).or_default().push(exit_id);
                    }
                    self.exits.push(site);
                }
                ControlFlow::Continue(Some(Compiled {
                    entry: base,
                    chain: base + 4 * built.chain_pos,
                    body: base + 4 * built.body_pos,
                }))
            }
            None => ControlFlow::Break(()),
        }
    }

    /// Returns the exit site left by the last unpatched direct exit, if any.
    pub(crate) fn take_pending_link(&mut self) -> Option<u32> {
        let id = self.pending_link;
        self.pending_link = 0;
        (id != 0).then(|| id - 1)
    }

    /// Patches direct exit `exit_id` to jump directly to `target_chain`.
    pub(crate) fn link_exit(
        &mut self,
        exit_id: u32,
        target_block: u32,
        target_eip: u32,
        target_chain: usize,
    ) {
        if target_eip >= self.trap_lo && u64::from(target_eip) < self.trap_hi {
            return;
        }
        let Some(buf) = &mut self.buf else {
            return;
        };
        let Some(site) = self.exits.get_mut(exit_id as usize) else {
            return;
        };
        if site.target_eip != target_eip || site.linked_to.is_some() {
            return;
        }
        let word = Asm::b_far_word(site.patch_addr, target_chain);
        // SAFETY: generated code is not running while the run loop links
        // exits, and `patch_addr` is a 4-byte-aligned `b` instruction in
        // `buf`.
        if unsafe { buf.patch_words(site.patch_addr as *const u8, &[word]) } {
            site.linked_to = Some(target_block);
            self.incoming.entry(target_block).or_default().push(exit_id);
        }
    }

    /// Restores all direct exits patched to jump to `target_block`.
    pub(crate) fn unlink_target(&mut self, target_block: u32) {
        let Some(list) = self.incoming.remove(&target_block) else {
            return;
        };
        let Some(buf) = &mut self.buf else {
            return;
        };
        for exit_id in list {
            if let Some(site) = self.exits.get_mut(exit_id as usize)
                && site.linked_to == Some(target_block)
            {
                // SAFETY: generated code is not running while blocks are
                // invalidated, and `slow_word` restores the original branch
                // to the slow-exit stub.
                unsafe { buf.patch_words(site.patch_addr as *const u8, &[site.slow_word]) };
                site.linked_to = None;
            }
        }
    }

    /// Restores every active direct-chain link to its slow-exit stub.
    fn unlink_all(&mut self) {
        let Some(buf) = &mut self.buf else {
            self.incoming.clear();
            return;
        };
        for (target_block, list) in self.incoming.drain() {
            for exit_id in list {
                if let Some(site) = self.exits.get_mut(exit_id as usize)
                    && site.linked_to == Some(target_block)
                {
                    // SAFETY: generated code is not running during trap-range
                    // updates, and `slow_word` restores the original branch.
                    unsafe { buf.patch_words(site.patch_addr as *const u8, &[site.slow_word]) };
                    site.linked_to = None;
                }
            }
        }
    }

    /// Block indices that currently have incoming direct-chain links.
    pub(crate) fn linked_targets(&self) -> Vec<u32> {
        self.incoming.keys().copied().collect()
    }

    /// Forgets all generated code. No block may keep an entry.
    pub(crate) fn reset(&mut self) {
        self.pending_link = 0;
        self.exits.clear();
        self.incoming.clear();
        if let Some(buf) = &mut self.buf {
            buf.reset();
            self.place_dispatcher();
        }
    }

    /// The result of the instruction the last [`run`] stopped at.
    pub(crate) fn take_step(&mut self) -> Option<Step> {
        self.step.take()
    }

    /// Blocks run as host code so far, if this CPU generates code.
    #[cfg(test)]
    pub(crate) fn native_runs(&self) -> Option<u64> {
        self.buf.as_ref().map(|_| self.runs)
    }
}

/// Runs the generated code at `entry`, compiled from exactly `ops` (block
/// `block`'s), and the compiled blocks it goes on to; returns the status
/// (module docs).
pub(crate) fn run(
    entry: usize,
    cpu: &mut InterpCpu,
    ops: &[Uop],
    block: u32,
    bus: &mut dyn Bus,
) -> u64 {
    // SAFETY: only the trait object's lifetime changes. The pointer is
    // cleared below, before the borrow it came from ends.
    let bus = unsafe {
        std::mem::transmute::<NonNull<dyn Bus + '_>, NonNull<dyn Bus + 'static>>(NonNull::from(bus))
    };
    cpu.jit.bus = Some(bus);
    cpu.jit.cur = block;
    cpu.jit.pending_link = 0;
    cpu.jit.runs += 1;
    // SAFETY: `entry` is an address `State::compile` returned for these
    // ops, in a buffer not reset since (the cache drops every entry when it
    // resets the buffer), and the code there is a C function of this type.
    let code: unsafe extern "C" fn(*mut InterpCpu, *const Uop) -> u64 =
        unsafe { std::mem::transmute(entry) };
    // SAFETY: the code reaches the CPU, the ops and (through the helpers)
    // the bus only by these pointers, all from borrows this function holds
    // and does not use until the call returns.
    let status = unsafe { code(std::ptr::from_mut(cpu), ops.as_ptr()) };
    cpu.jit.bus = None;
    if let Some(payload) = cpu.jit.panic.take() {
        std::panic::resume_unwind(payload);
    }
    status
}

/// Runs `f` with the CPU and bus of the [`run`] in progress and returns its
/// status. A panic in `f` (a bus handler's, say) must not unwind through
/// generated code: it is kept, the code is told to return, and [`run`]
/// resumes it.
///
/// # Safety
/// Called from a helper generated code called, with the CPU pointer that
/// code was given.
unsafe fn guarded(
    cpu: *mut InterpCpu,
    i: u32,
    f: impl FnOnce(&mut InterpCpu, &mut dyn Bus) -> u64,
) -> u64 {
    let run = std::panic::AssertUnwindSafe(|| {
        // SAFETY: `run` passed this pointer from its exclusive borrow, which
        // it does not use while the code runs, and generated code holds no
        // reference into the CPU across a call.
        let cpu = unsafe { &mut *cpu };
        // SAFETY: as above, for the bus `run` stored: a different object.
        match cpu.jit.bus.map(|mut b| unsafe { b.as_mut() }) {
            Some(bus) => f(cpu, bus),
            None => stopped(cpu, i, Stop::Fatal("interp: generated code ran outside a run".into())),
        }
    });
    match std::panic::catch_unwind(run) {
        Ok(status) => status,
        Err(payload) => {
            // SAFETY: the references made above ended with the closure.
            unsafe { (*cpu).jit.panic = Some(payload) };
            STOPPED | u64::from(i)
        }
    }
}

/// Leaves `stop` as instruction `i`'s result, with the registers it found.
fn stopped(cpu: &mut InterpCpu, i: u32, stop: Stop) -> u64 {
    cpu.snap = Snap { gpr: cpu.gpr, flags: cpu.flags };
    cpu.jit.step = Some(Err(stop));
    STOPPED | u64::from(i)
}

/// Runs instruction `i` of the block by its handler.
///
/// # Safety
/// Called by generated code with the pointers [`run`] gave it; `u` is
/// instruction `i` of the block's ops.
unsafe extern "C" fn h_uop(cpu: *mut InterpCpu, u: *const Uop, i: u32) -> u64 {
    // SAFETY: `u` points into the ops `run` borrows for the whole call.
    let u = unsafe { &*u };
    let body = |cpu: &mut InterpCpu, bus: &mut dyn Bus| {
        cpu.snap = Snap { gpr: cpu.gpr, flags: cpu.flags };
        match (u.h)(cpu, u, bus) {
            Ok(Flow::Next) => {
                if cpu.mem.smc.is_empty() {
                    0
                } else {
                    cpu.eip = u.next;
                    ENDED
                }
            }
            step => {
                cpu.jit.step = Some(step);
                STOPPED | u64::from(i)
            }
        }
    };
    // SAFETY: the caller's contract.
    unsafe { guarded(cpu, i, body) }
}

/// Loads `bits` (8, 16 or 32) at `va` for instruction `i`: the value, zero
/// extended, or a status with bit 32 set.
///
/// # Safety
/// As [`h_uop`].
unsafe extern "C" fn h_load(cpu: *mut InterpCpu, va: u32, i: u32, bits: u32) -> u64 {
    let body = |cpu: &mut InterpCpu, bus: &mut dyn Bus| match cpu.load(va, bits, bus) {
        Ok(v) => u64::from(v),
        Err(stop) => stopped(cpu, i, stop),
    };
    // SAFETY: the caller's contract.
    unsafe { guarded(cpu, i, body) }
}

/// Stores the low `bits` (8, 16 or 32) of `v` at `va` for instruction `i`:
/// 0, [`STOPPED`] (nothing was stored), or [`ENDED`] when the store changed
/// code (`eip` is then stored past the instruction; one that is not
/// complete yet stores its own).
///
/// # Safety
/// As [`h_uop`].
unsafe extern "C" fn h_store(
    cpu: *mut InterpCpu,
    va: u32,
    v: u32,
    u: *const Uop,
    i: u32,
    bits: u32,
) -> u64 {
    // SAFETY: `u` points into the ops `run` borrows for the whole call.
    let next = unsafe { (*u).next };
    let body = |cpu: &mut InterpCpu, bus: &mut dyn Bus| match cpu.store(va, bits, v, bus) {
        Ok(()) if cpu.mem.smc.is_empty() => 0,
        Ok(()) => {
            cpu.eip = next;
            ENDED
        }
        Err(stop) => stopped(cpu, i, stop),
    };
    // SAFETY: the caller's contract.
    unsafe { guarded(cpu, i, body) }
}

/// Loads 64 bits at `va` for instruction `i` into [`State::tmp`]: 0, or a
/// [`STOPPED`] status.
///
/// # Safety
/// As [`h_uop`].
unsafe extern "C" fn h_load64(cpu: *mut InterpCpu, va: u32, i: u32) -> u64 {
    let body = |cpu: &mut InterpCpu, bus: &mut dyn Bus| match cpu.load64(va, bus) {
        Ok(v) => {
            cpu.jit.tmp = v;
            0
        }
        Err(stop) => stopped(cpu, i, stop),
    };
    // SAFETY: the caller's contract.
    unsafe { guarded(cpu, i, body) }
}

/// Stores the 64 bits `v` at `va` for instruction `i`, with the statuses
/// of [`h_store`].
///
/// # Safety
/// As [`h_uop`].
unsafe extern "C" fn h_store64(cpu: *mut InterpCpu, va: u32, v: u64, u: *const Uop, i: u32) -> u64 {
    // SAFETY: `u` points into the ops `run` borrows for the whole call.
    let next = unsafe { (*u).next };
    let body = |cpu: &mut InterpCpu, bus: &mut dyn Bus| match cpu.store64(va, v, bus) {
        Ok(()) if cpu.mem.smc.is_empty() => 0,
        Ok(()) => {
            cpu.eip = next;
            ENDED
        }
        Err(stop) => stopped(cpu, i, stop),
    };
    // SAFETY: the caller's contract.
    unsafe { guarded(cpu, i, body) }
}

/// `ST(d) = ST(d) op s` as the interpreter does it (`s` as a double's bits),
/// for the cases generated code leaves to it: a divisor of zero and a NaN
/// result.
///
/// # Safety
/// As [`h_uop`].
unsafe extern "C" fn h_fapply(cpu: *mut InterpCpu, op: u32, d: u32, s: u64) -> u64 {
    // SAFETY: the caller's contract; no bus access.
    let cpu = unsafe { &mut *cpu };
    cpu.fapply(op, d, f64::from_bits(s));
    0
}

/// Whether condition `cc` holds.
///
/// # Safety
/// As [`h_uop`].
unsafe extern "C" fn h_cond(cpu: *mut InterpCpu, cc: u32) -> u32 {
    // SAFETY: the caller's contract; only the flags are read.
    let cpu = unsafe { &*cpu };
    u32::from(cpu.flags.cond(cc))
}

/// The carry flag, 0 or 1, for `INC` and `DEC`, which keep it.
///
/// # Safety
/// As [`h_uop`].
unsafe extern "C" fn h_cf(cpu: *mut InterpCpu) -> u32 {
    // SAFETY: the caller's contract; only the flags are read.
    let cpu = unsafe { &*cpu };
    cpu.flags.cf()
}

/// The arithmetic forms compiled to host instructions: the operation and
/// whether the form is `r OP= rm` (0), `rm OP= r` (1) or `rm OP= imm` (2).
fn alu_form(code: C) -> Option<(u8, u8)> {
    Some(match code {
        C::Add_r32_rm32 => (ADD, 0),
        C::Or_r32_rm32 => (OR, 0),
        C::And_r32_rm32 => (AND, 0),
        C::Sub_r32_rm32 => (SUB, 0),
        C::Xor_r32_rm32 => (XOR, 0),
        C::Cmp_r32_rm32 => (CMP, 0),
        C::Add_rm32_r32 => (ADD, 1),
        C::Or_rm32_r32 => (OR, 1),
        C::And_rm32_r32 => (AND, 1),
        C::Sub_rm32_r32 => (SUB, 1),
        C::Xor_rm32_r32 => (XOR, 1),
        C::Cmp_rm32_r32 => (CMP, 1),
        C::Test_rm32_r32 => (TEST, 1),
        C::Add_rm32_imm32 | C::Add_rm32_imm8 | C::Add_EAX_imm32 => (ADD, 2),
        C::Or_rm32_imm32 | C::Or_rm32_imm8 | C::Or_EAX_imm32 => (OR, 2),
        C::And_rm32_imm32 | C::And_rm32_imm8 | C::And_EAX_imm32 => (AND, 2),
        C::Sub_rm32_imm32 | C::Sub_rm32_imm8 | C::Sub_EAX_imm32 => (SUB, 2),
        C::Xor_rm32_imm32 | C::Xor_rm32_imm8 | C::Xor_EAX_imm32 => (XOR, 2),
        C::Cmp_rm32_imm32 | C::Cmp_rm32_imm8 | C::Cmp_EAX_imm32 => (CMP, 2),
        C::Test_rm32_imm32 | C::Test_rm32_imm32_F7r1 | C::Test_EAX_imm32 => (TEST, 2),
        _ => return None,
    })
}

/// The NEON instructions of a binary MMX form, `v0 = v0 OP v1` on the low
/// 64 bits (the destination in `v0`, the source in `v1`; `v2` is scratch).
/// Each word is what Apple's assembler gives for the text beside it; the
/// lanes and rules are the interpreter's (`simd::mmx_int`).
fn mmx_words(code: C) -> Option<&'static [u32]> {
    Some(match code {
        C::Paddb_mm_mmm64 => &[0x0E21_8400],   // add v0.8b, v0.8b, v1.8b
        C::Paddw_mm_mmm64 => &[0x0E61_8400],   // add v0.4h
        C::Paddd_mm_mmm64 => &[0x0EA1_8400],   // add v0.2s
        C::Paddsb_mm_mmm64 => &[0x0E21_0C00],  // sqadd v0.8b
        C::Paddsw_mm_mmm64 => &[0x0E61_0C00],  // sqadd v0.4h
        C::Paddusb_mm_mmm64 => &[0x2E21_0C00], // uqadd v0.8b
        C::Paddusw_mm_mmm64 => &[0x2E61_0C00], // uqadd v0.4h
        C::Psubb_mm_mmm64 => &[0x2E21_8400],   // sub v0.8b
        C::Psubw_mm_mmm64 => &[0x2E61_8400],   // sub v0.4h
        C::Psubd_mm_mmm64 => &[0x2EA1_8400],   // sub v0.2s
        C::Psubsb_mm_mmm64 => &[0x0E21_2C00],  // sqsub v0.8b
        C::Psubsw_mm_mmm64 => &[0x0E61_2C00],  // sqsub v0.4h
        C::Psubusb_mm_mmm64 => &[0x2E21_2C00], // uqsub v0.8b
        C::Psubusw_mm_mmm64 => &[0x2E61_2C00], // uqsub v0.4h
        C::Pand_mm_mmm64 => &[0x0E21_1C00],    // and v0.8b
        C::Pandn_mm_mmm64 => &[0x0E60_1C20],   // bic v0.8b, v1.8b, v0.8b
        C::Por_mm_mmm64 => &[0x0EA1_1C00],     // orr v0.8b
        C::Pxor_mm_mmm64 => &[0x2E21_1C00],    // eor v0.8b
        C::Pcmpeqb_mm_mmm64 => &[0x2E21_8C00], // cmeq v0.8b
        C::Pcmpeqw_mm_mmm64 => &[0x2E61_8C00], // cmeq v0.4h
        C::Pcmpeqd_mm_mmm64 => &[0x2EA1_8C00], // cmeq v0.2s
        C::Pcmpgtb_mm_mmm64 => &[0x0E21_3400], // cmgt v0.8b
        C::Pcmpgtw_mm_mmm64 => &[0x0E61_3400], // cmgt v0.4h
        C::Pcmpgtd_mm_mmm64 => &[0x0EA1_3400], // cmgt v0.2s
        C::Pmullw_mm_mmm64 => &[0x0E61_9C00],  // mul v0.4h
        // smull v2.4s, v0.4h, v1.4h; shrn v0.4h, v2.4s, #16
        C::Pmulhw_mm_mmm64 => &[0x0E61_C002, 0x0F10_8440],
        // umull v2.4s, v0.4h, v1.4h; shrn v0.4h, v2.4s, #16
        C::Pmulhuw_mm_mmm64 => &[0x2E61_C002, 0x0F10_8440],
        // smull v2.4s, v0.4h, v1.4h; addp v0.4s, v2.4s, v2.4s
        C::Pmaddwd_mm_mmm64 => &[0x0E61_C002, 0x4EA2_BC40],
        C::Pavgb_mm_mmm64 => &[0x2E21_1400],  // urhadd v0.8b
        C::Pavgw_mm_mmm64 => &[0x2E61_1400],  // urhadd v0.4h
        C::Pmaxsw_mm_mmm64 => &[0x0E61_6400], // smax v0.4h
        C::Pminsw_mm_mmm64 => &[0x0E61_6C00], // smin v0.4h
        C::Pmaxub_mm_mmm64 => &[0x2E21_6400], // umax v0.8b
        C::Pminub_mm_mmm64 => &[0x2E21_6C00], // umin v0.8b
        // uabd v0.8b, v0.8b, v1.8b; uaddlv h0, v0.8b
        C::Psadbw_mm_mmm64 => &[0x2E21_7400, 0x2E30_3800],
        C::Punpcklbw_mm_mmm32 => &[0x0E01_3800], // zip1 v0.8b
        C::Punpckhbw_mm_mmm64 => &[0x0E01_7800], // zip2 v0.8b
        C::Punpcklwd_mm_mmm32 => &[0x0E41_3800], // zip1 v0.4h
        C::Punpckhwd_mm_mmm64 => &[0x0E41_7800], // zip2 v0.4h
        C::Punpckldq_mm_mmm32 => &[0x0E81_3800], // zip1 v0.2s
        C::Punpckhdq_mm_mmm64 => &[0x0E81_7800], // zip2 v0.2s
        // mov v0.d[1], v1.d[0]; sqxtn v0.8b, v0.8h
        C::Packsswb_mm_mmm64 => &[0x6E18_0420, 0x0E21_4800],
        // mov v0.d[1], v1.d[0]; sqxtun v0.8b, v0.8h
        C::Packuswb_mm_mmm64 => &[0x6E18_0420, 0x2E21_2800],
        // mov v0.d[1], v1.d[0]; sqxtn v0.4h, v0.4s
        C::Packssdw_mm_mmm64 => &[0x6E18_0420, 0x0E61_4800],
        _ => return None,
    })
}

/// An MMX shift by an immediate: lane bits and kind (0 left, 1 logical
/// right, 2 arithmetic right), as `simd::shift_lanes` takes them.
fn mmx_shift(code: C) -> Option<(u32, u8)> {
    Some(match code {
        C::Psllw_mm_imm8 => (16, 0),
        C::Pslld_mm_imm8 => (32, 0),
        C::Psllq_mm_imm8 => (64, 0),
        C::Psrlw_mm_imm8 => (16, 1),
        C::Psrld_mm_imm8 => (32, 1),
        C::Psrlq_mm_imm8 => (64, 1),
        C::Psraw_mm_imm8 => (16, 2),
        C::Psrad_mm_imm8 => (32, 2),
        _ => return None,
    })
}

/// Whether `m` is a `SETcc`.
fn is_setcc(m: Mnemonic) -> bool {
    use Mnemonic as M;
    matches!(
        m,
        M::Seto
            | M::Setno
            | M::Setb
            | M::Setae
            | M::Sete
            | M::Setne
            | M::Setbe
            | M::Seta
            | M::Sets
            | M::Setns
            | M::Setp
            | M::Setnp
            | M::Setl
            | M::Setge
            | M::Setle
            | M::Setg
    )
}

/// A 32-bit general register's number, 0-7.
fn gpr32(r: Register) -> Option<u8> {
    let n = r as u32;
    (Register::EAX as u32..=Register::EDI as u32)
        .contains(&n)
        .then(|| (n - Register::EAX as u32) as u8)
}

/// An XMM register operand's number, 0-7.
fn xmm_reg(r: Register) -> Option<u8> {
    let n = r as u32;
    (Register::XMM0 as u32..=Register::XMM7 as u32)
        .contains(&n)
        .then(|| (n - Register::XMM0 as u32) as u8)
}

/// The NEON words of SSE arithmetic as `simd`'s `fop` does it, lane by
/// lane, `v2 = v0 OP v1`: the operation, then a NaN result becomes the
/// default NaN, then a NaN in `b` becomes `b` quieted, then a NaN in `a`
/// becomes `a` quieted (`a` wins). Uses `v3` to `v6`.
const SSE_NAN_RULES: [u32; 12] = [
    0x4E22_E443, // fcmeq v3.4s, v2.4s, v2.4s
    0x4F07_67E4, // movi v4.4s, #0xff, lsl #24
    0x4F06_5404, // orr v4.4s, #0xc0, lsl #16: 0xffc00000
    0x6EE3_1C82, // bif v2.16b, v4.16b, v3.16b
    0x4EA1_1C25, // mov v5.16b, v1.16b
    0x4F02_5405, // orr v5.4s, #0x40, lsl #16
    0x4E21_E426, // fcmeq v6.4s, v1.4s, v1.4s
    0x6EE6_1CA2, // bif v2.16b, v5.16b, v6.16b
    0x4EA0_1C05, // mov v5.16b, v0.16b
    0x4F02_5405, // orr v5.4s, #0x40, lsl #16
    0x4E20_E406, // fcmeq v6.4s, v0.4s, v0.4s
    0x6EE6_1CA2, // bif v2.16b, v5.16b, v6.16b
];

/// MXCSR's FTZ on `v2`, as `simd`'s `ftz` does it: a denormal lane keeps
/// only its sign. Uses `v3` to `v5`.
const SSE_FTZ: [u32; 12] = [
    0x4F03_67E3, // movi v3.4s, #0x7f, lsl #24
    0x4F04_5403, // orr v3.4s, #0x80, lsl #16: 0x7f800000
    0x4E23_1C44, // and v4.16b, v2.16b, v3.16b
    0x4EA0_9884, // cmeq v4.4s, v4.4s, #0
    0x6F07_67E3, // mvni v3.4s, #0xff, lsl #24
    0x6F04_5403, // bic v3.4s, #0x80, lsl #16: 0x007fffff
    0x4E23_1C45, // and v5.16b, v2.16b, v3.16b
    0x4EA5_8CA5, // cmtst v5.4s, v5.4s, v5.4s
    0x4E25_1C84, // and v4.16b, v4.16b, v5.16b
    0x4F04_6403, // movi v3.4s, #0x80, lsl #24
    0x4E23_1C45, // and v5.16b, v2.16b, v3.16b
    0x6EA4_1CA2, // bit v2.16b, v5.16b, v4.16b
];

/// An MMX register operand's number, 0-7.
fn mm_reg(r: Register) -> Option<u8> {
    let n = r as u32;
    (Register::MM0 as u32..=Register::MM7 as u32)
        .contains(&n)
        .then(|| (n - Register::MM0 as u32) as u8)
}

/// Elements of a `REP MOVS` or `REP STOS` that generated code runs before
/// the handler takes the rest (and looks for a kick as it goes).
const STRING_RUN: u32 = 64;

/// The dispatcher (module docs): entered by a branch from a block's end,
/// with the frame and the registers of [`generate`]'s prologue and `w9` =
/// the `eip` the block stored.
fn dispatcher(o: &Off) -> Vec<u32> {
    let mut a = Asm::default();
    let mut out = Vec::new();
    // Kicked.
    a.ldrb(10, KICK, 0);
    out.push(a.cbnz_w(10));
    // In the trap range.
    a.ldr_w(10, 19, o.trap_lo);
    a.cmp_w(9, 10);
    let below = a.b_cond(3); // b.lo
    a.ldr_x(10, 19, o.trap_hi);
    a.word(0xEB0A_013F); // cmp x9, x10
    out.push(a.b_cond(3)); // b.lo
    let here = a.pos();
    a.patch(below, here);
    // A restriction not yet acknowledged. A plain load is enough to see it
    // (soon after it is made): the run loop acknowledges it, with the
    // ordering `Mem::poll` gives.
    a.ldr_x(10, GENERATION, 0);
    a.ldr_x(11, 19, o.seen);
    a.word(0xEB0B_015F); // cmp x10, x11
    out.push(a.b_cond(1)); // b.ne
    // The link for eip.
    a.word(0x1200_312B); // and w11, w9, #0x1fff
    a.word(0x8B0B_172A); // add x10, x25, x11, lsl #5
    a.ldr_w(12, 10, 0);
    a.cmp_w(12, 9);
    out.push(a.b_cond(1));
    a.ldr_x(13, 10, 16);
    out.push(a.cbz_x(13));
    // Its page-table entries still hold.
    a.lsr12(12, 9);
    a.ldr_w_idx4(12, PT, 12);
    a.ldr_w(14, 10, 4);
    a.cmp_w(12, 14);
    out.push(a.b_cond(1));
    a.ldr_w(14, 10, 8);
    let one_page = a.cbz_w(14);
    a.lsr12(12, 9);
    a.add_w_imm(12, 12, 1);
    a.word(0x1200_4D8C); // and w12, w12, #0xfffff
    a.ldr_w_idx4(12, PT, 12);
    a.cmp_w(12, 14);
    out.push(a.b_cond(1));
    let here = a.pos();
    a.patch(one_page, here);
    // Into it.
    a.ldr_w(12, 10, 12);
    a.str_w(12, 19, o.cur);
    a.ldr_x(20, 10, 24);
    a.word(0xD61F_01A0); // br x13
    let here = a.pos();
    for at in out {
        a.patch(at, here);
    }
    a.zero_x0();
    a.epilogue();
    a.code
}

/// Result of generating one block's code.
struct Built {
    code: Vec<u32>,
    /// Word offset of the direct-chain entry inside `code`.
    chain_pos: usize,
    /// Word offset of the block body (past the prologue and chain entry).
    body_pos: usize,
    /// Patchable direct-exit sites emitted by this block.
    exits: Vec<ExitSite>,
}

/// Generates the code of a block for a machine with `pages` pages of RAM,
/// to be placed at `base`, with the dispatcher at `dispatch`.
#[expect(clippy::too_many_arguments, reason = "internal codegen entry")]
fn generate<F: Fn(u32) -> Option<(u32, usize)>>(
    ops: &[Uop],
    o: &Off,
    pages: u32,
    base: usize,
    dispatch: usize,
    block: u32,
    start: u32,
    ops_ptr: usize,
    first_exit_id: u32,
    trap: (u32, u64),
    resolve: F,
) -> Built {
    let mut g = Gen {
        a: Asm::default(),
        o,
        pages,
        exits: Vec::new(),
        direct_exits: Vec::new(),
        operands: None,
        base,
        dispatch,
    };
    g.a.prologue();
    for k in 0..4 {
        g.a.ldr_x(PT + k, 19, o.tables + 8 * k);
    }
    for (k, reg) in [LINKS, KICK, GENERATION].into_iter().enumerate() {
        g.a.ldr_x(reg, 19, o.chain + 8 * k as u32);
    }
    let to_body = g.a.b();

    // Direct-chain entry: checks kick and write-tracking generation, updates
    // `cur` and `x20`, and falls straight through into the block body.
    let chain_pos = g.a.pos();
    g.a.ldrb(10, KICK, 0);
    let kick_leave = g.a.cbnz_w(10);
    g.a.ldr_x(10, GENERATION, 0);
    g.a.ldr_x(11, 19, o.seen);
    g.a.word(0xEB0B_015F); // cmp x10, x11
    let gen_leave = g.a.b_cond(1); // b.ne
    g.a.mov_w_imm(10, block);
    g.a.str_w(10, 19, o.cur);
    g.a.mov_x_imm(20, ops_ptr as u64);

    let body_pos = g.a.pos();
    g.a.patch(to_body, body_pos);
    let mut open = true;
    for (i, u) in ops.iter().enumerate() {
        open = g.uop(i as u32, u);
    }
    if open && let Some(last) = ops.last() {
        g.direct_exit(last.next);
    }

    // Cold leave stub for `chain_entry` when kicked or generation changed.
    let leave_pos = g.a.pos();
    g.a.patch(kick_leave, leave_pos);
    g.a.patch(gen_leave, leave_pos);
    g.set_eip(start);
    g.a.zero_x0();
    let leave_to_exit = g.a.b();

    // Cold slow-exit stubs for each constant-target direct exit.
    let mut built_exits = Vec::with_capacity(g.direct_exits.len());
    let direct_exits = std::mem::take(&mut g.direct_exits);
    for (k, (patch_pos, target_eip)) in direct_exits.into_iter().enumerate() {
        let slow_pos = g.a.pos();
        let exit_id = first_exit_id + k as u32;
        g.set_eip(target_eip);
        g.a.mov_w_imm(10, exit_id + 1);
        g.a.str_w(10, 19, o.pending_link);
        g.a.zero_x0();
        let to_epi = g.a.b();
        g.exits.push(to_epi);

        let patch_addr = base + 4 * patch_pos;
        let slow_addr = base + 4 * slow_pos;
        let slow_word = Asm::b_far_word(patch_addr, slow_addr);
        let in_trap = target_eip >= trap.0 && u64::from(target_eip) < trap.1;
        let resolved = if in_trap {
            None
        } else if target_eip == start {
            Some((block, base + 4 * chain_pos))
        } else {
            resolve(target_eip)
        };
        let (init_word, linked_to) = match resolved {
            Some((target_bi, target_chain)) => {
                (Asm::b_far_word(patch_addr, target_chain), Some(target_bi))
            }
            None => (slow_word, None),
        };
        g.a.code[patch_pos] = init_word;
        built_exits.push(ExitSite { patch_addr, slow_word, target_eip, linked_to });
    }

    let exit = g.a.pos();
    g.a.patch(leave_to_exit, exit);
    g.a.epilogue();
    for at in std::mem::take(&mut g.exits) {
        g.a.patch(at, exit);
    }
    Built { code: g.a.code, chain_pos, body_pos, exits: built_exits }
}

/// An `Asm` load or store of a register at an offset (`ldrb`, `strh`, ...).
type Access = fn(&mut Asm, u32, u32, u32);

/// Bytes of one x87 register ([`crate::f80::Fpr`]).
const FPR: u32 = size_of::<crate::f80::Fpr>() as u32;

/// Guest ESP's register number.
const ESP: u8 = 4;

/// The registers holding the tables of [`State::tables`], in its order.
const PT: u32 = 21;
const RESTRICTION: u32 = 22;
const RAM: u32 = 23;
const CODE: u32 = 24;

/// Bit numbers of the page-table entry flags (`mem`).
const PTE_READ: u32 = crate::mem::READ.trailing_zeros();
const PTE_WRITE: u32 = crate::mem::WRITE.trailing_zeros();
const PTE_MMIO: u32 = crate::mem::MMIO.trailing_zeros();

/// One block's code under construction. Scratch registers: `w0`-`w4` for
/// helper arguments and results, `w9` for constants and addresses, `w10`
/// to `w15` for values; none is kept across a helper call.
struct Gen<'a> {
    a: Asm,
    o: &'a Off,
    pages: u32,
    /// Branches to the epilogue, patched when its place is known.
    exits: Vec<usize>,
    /// Patchable direct-exit slots `(patch_pos, target_eip)`.
    direct_exits: Vec<(usize, u32)>,
    /// The instruction whose operands are still in `w10`, `w11` and `w12`
    /// and how its flags were recorded: a conditional jump right after it
    /// can test them with host flags.
    operands: Option<(u32, Op)>,
    /// Where the code will be placed, and the dispatcher's address.
    base: usize,
    dispatch: usize,
}

impl Gen<'_> {
    fn gpr(&self, r: u8) -> u32 {
        self.o.gpr + 4 * u32::from(r)
    }

    /// The byte of 8-bit register `r` (AL CL DL BL AH CH DH BH): the low
    /// byte of the first four registers, or the second byte for AH to BH.
    fn gpr8(&self, r: u8) -> u32 {
        self.o.gpr + 4 * u32::from(r & 3) + u32::from(r >> 2)
    }

    /// Returns `x0` if it is not 0.
    fn exit_if_status(&mut self) {
        let at = self.a.cbnz_x(0);
        self.exits.push(at);
    }

    /// Returns `x0` if it is a [`STOPPED`] status.
    fn exit_if_stopped(&mut self) {
        let at = self.a.tbnz_bit32(0);
        self.exits.push(at);
    }

    /// The block is over, `eip` is stored and `w9` holds it: on to the
    /// dispatcher (used for dynamic/indirect branch targets).
    fn finish(&mut self) {
        let here = self.base + 4 * self.a.pos();
        self.a.b_far(here, self.dispatch);
    }

    /// Emits a single patchable `b` slot targeting constant guest `target_eip`.
    fn direct_exit(&mut self, target_eip: u32) {
        let patch_pos = self.a.b();
        self.direct_exits.push((patch_pos, target_eip));
    }

    fn call(&mut self, helper: u32) {
        self.a.ldr_x(16, 19, self.o.helpers + 8 * helper);
        self.a.blr(16);
    }

    /// `xD` = the address of instruction `i`'s [`Uop`].
    fn uop_ptr(&mut self, i: u32, d: u32) {
        self.a.mov_w_imm(9, i * size_of::<Uop>() as u32);
        self.a.add_x(d, 20, 9);
    }

    fn set_eip(&mut self, eip: u32) {
        self.a.mov_w_imm(9, eip);
        self.a.str_w(9, 19, self.o.eip);
    }

    /// `wD` = the address of a memory operand, as `fast`'s `addr` computes
    /// it.
    fn addr(&mut self, e: &Ea, d: u32) {
        if e.base == NONE {
            self.a.mov_w_imm(d, e.disp);
        } else {
            self.a.ldr_w(d, 19, self.gpr(e.base));
            if e.disp != 0 {
                if e.disp < 4096 {
                    self.a.add_w_imm(d, d, e.disp);
                } else if e.disp.wrapping_neg() < 4096 {
                    self.a.sub_w_imm(d, d, e.disp.wrapping_neg());
                } else {
                    self.a.mov_w_imm(9, e.disp);
                    self.a.add_w(d, d, 9);
                }
            }
        }
        if e.index != NONE {
            self.a.ldr_w(9, 19, self.gpr(e.index));
            self.a.add_w_lsl(d, d, 9, u32::from(e.shift));
        }
        if e.fs {
            self.a.ldr_w(9, 19, self.o.fs);
            self.a.add_w(d, d, 9);
        }
    }

    /// The start of a `bytes`-byte access to the address in `w1` that the
    /// code makes itself: `x9` = the offset in the page, `w11` = the
    /// page-table entry, `x12` = the physical page, in RAM. Returns the
    /// branches taken when the access is not such a one (it crosses a
    /// page, or the page is not RAM, or the entry lacks `need`), which go
    /// to the helper.
    fn translate(&mut self, need: u32, bytes: u32) -> Vec<usize> {
        let mut slow = Vec::with_capacity(8);
        self.a.low12(9, 1);
        self.a.cmp_w_imm(9, 0x1000 - bytes);
        slow.push(self.a.b_hi());
        self.a.lsr12(10, 1);
        self.a.ldr_w_idx4(11, PT, 10);
        slow.push(self.a.tbz_w(11, need));
        slow.push(self.a.tbnz_w(11, PTE_MMIO));
        self.a.lsr12(12, 11);
        self.a.mov_w_imm(13, self.pages);
        self.a.cmp_w(12, 13);
        slow.push(self.a.b_hs());
        self.a.ldrb_idx(13, RESTRICTION, 12);
        slow
    }

    /// `w0` = the `bits` (8, 16 or 32) at the address in `w1`, read in
    /// place: RAM that write tracking has not closed, as `Mem::read` reads
    /// it. Returns the branches taken for any other access, which reads
    /// nothing.
    fn load_in_place(&mut self, bits: u32) -> Vec<usize> {
        let mut slow = self.translate(PTE_READ, bits / 8);
        // Closed (2) stops a load; read-only (1) does not.
        slow.push(self.a.tbnz_w(13, 1));
        self.a.add_x_lsl12(12, 9, 12);
        match bits {
            8 => self.a.ldrb_idx(0, RAM, 12),
            16 => self.a.ldrh_idx(0, RAM, 12),
            _ => self.a.ldr_w_idx(0, RAM, 12),
        }
        slow
    }

    /// Stores the low `bits` (8, 16 or 32) of `w2` at the address in `w1`
    /// in place: RAM with no restriction and no decoded code on its page,
    /// as `Mem::write_n` writes it. Returns the branches taken for any
    /// other access, which writes nothing.
    fn store_in_place(&mut self, bits: u32) -> Vec<usize> {
        let mut slow = self.translate(PTE_WRITE, bits / 8);
        slow.push(self.a.cbnz_w(13));
        self.a.ldrb_idx(13, CODE, 12);
        slow.push(self.a.cbnz_w(13));
        self.a.add_x_lsl12(12, 9, 12);
        match bits {
            8 => self.a.strb_idx(2, RAM, 12),
            16 => self.a.strh_idx(2, RAM, 12),
            _ => self.a.str_w_idx(2, RAM, 12),
        }
        slow
    }

    /// `x10` = the address of XMM register `r`.
    fn xmm_addr(&mut self, r: u8) {
        let off = self.o.xmm + 16 * u32::from(r);
        self.a.word(0x9100_0000 | off << 10 | 19 << 5 | 10); // add x10, x19, #off
    }

    /// `qV` = XMM register `r`.
    fn xmm_load(&mut self, v: u32, r: u8) {
        self.xmm_addr(r);
        self.a.word(0x3DC0_0000 | 10 << 5 | v); // ldr qV, [x10]
    }

    /// XMM register `r` = `qV`.
    fn xmm_store(&mut self, v: u32, r: u8) {
        self.xmm_addr(r);
        self.a.word(0x3D80_0000 | 10 << 5 | v); // str qV, [x10]
    }

    /// The physical address of a `bytes`-byte access at `w1` in `x12`, for
    /// an access made in place (`translate`'s checks; for a store, also no
    /// restriction and no decoded code), and for `aligned` an address that
    /// is a multiple of 16. Pushes the branches for anything else.
    fn in_place(&mut self, bytes: u32, write: bool, aligned: bool, slow: &mut Vec<usize>) {
        if aligned {
            self.a.word(0x7200_0C3F); // tst w1, #0xf
            slow.push(self.a.b_cond(1)); // b.ne
        }
        slow.extend(self.translate(if write { PTE_WRITE } else { PTE_READ }, bytes));
        if write {
            slow.push(self.a.cbnz_w(13));
            self.a.ldrb_idx(13, CODE, 12);
            slow.push(self.a.cbnz_w(13));
        } else {
            // Closed (2) stops a load; read-only (1) does not.
            slow.push(self.a.tbnz_w(13, 1));
        }
        self.a.add_x_lsl12(12, 9, 12);
    }

    /// The SSE forms of moves, shuffles and arithmetic on XMM registers,
    /// each as its `simd` handler does it. Everything is read before
    /// anything is written; an access that is not made in place (or a
    /// misaligned one, where the form needs alignment) runs the handler
    /// instead. False (nothing emitted) for the other forms.
    #[expect(clippy::too_many_lines, reason = "one table of forms")]
    fn sse(&mut self, i: u32, u: &Uop) -> bool {
        let ins = &u.ins;
        let code = ins.code();
        let mem = (0..ins.op_count()).any(|k| ins.op_kind(k) == OpKind::Memory);
        let ea = if mem {
            match ea_of(ins) {
                Some(ea) => Some(ea),
                None => return false,
            }
        } else {
            None
        };
        let reg = |k: u32| {
            (ins.op_kind(k) == OpKind::Register).then(|| xmm_reg(ins.op_register(k))).flatten()
        };
        enum Form {
            /// A whole register from a register or memory (aligned or not).
            In128(bool),
            /// A whole register to memory.
            Out128(bool),
            MovssIn,
            MovssOut,
            /// MOVLPS (0) or MOVHPS (1) from or to memory.
            HalfIn(u32),
            HalfOut(u32),
            Shufps(u32),
            /// The operation's word; scalar (lane 0 only) or packed.
            Arith(u32, bool),
            /// A bitwise or interleaving word, `v2 = v0 OP v1`.
            Bits(u32),
        }
        let form = match code {
            C::Movaps_xmm_xmmm128 => Form::In128(true),
            C::Movups_xmm_xmmm128 => Form::In128(false),
            C::Movaps_xmmm128_xmm | C::Movntps_m128_xmm => Form::Out128(true),
            C::Movups_xmmm128_xmm => Form::Out128(false),
            C::Movss_xmm_xmmm32 => Form::MovssIn,
            C::Movss_xmmm32_xmm => Form::MovssOut,
            C::Movlps_xmm_m64 => Form::HalfIn(0),
            C::Movhps_xmm_m64 => Form::HalfIn(1),
            C::Movlps_m64_xmm => Form::HalfOut(0),
            C::Movhps_m64_xmm => Form::HalfOut(1),
            C::Shufps_xmm_xmmm128_imm8 => Form::Shufps(u32::from(ins.immediate8())),
            C::Addps_xmm_xmmm128 => Form::Arith(0x4E21_D402, false),
            C::Subps_xmm_xmmm128 => Form::Arith(0x4EA1_D402, false),
            C::Mulps_xmm_xmmm128 => Form::Arith(0x6E21_DC02, false),
            C::Divps_xmm_xmmm128 => Form::Arith(0x6E21_FC02, false),
            C::Addss_xmm_xmmm32 => Form::Arith(0x4E21_D402, true),
            C::Subss_xmm_xmmm32 => Form::Arith(0x4EA1_D402, true),
            C::Mulss_xmm_xmmm32 => Form::Arith(0x6E21_DC02, true),
            C::Divss_xmm_xmmm32 => Form::Arith(0x6E21_FC02, true),
            C::Andps_xmm_xmmm128 => Form::Bits(0x4E21_1C02),
            C::Andnps_xmm_xmmm128 => Form::Bits(0x4E60_1C22),
            C::Orps_xmm_xmmm128 => Form::Bits(0x4EA1_1C02),
            C::Xorps_xmm_xmmm128 => Form::Bits(0x6E21_1C02),
            C::Unpcklps_xmm_xmmm128 => Form::Bits(0x4E81_3802),
            C::Unpckhps_xmm_xmmm128 => Form::Bits(0x4E81_7802),
            _ => return false,
        };
        // The register operands this form needs, all XMM.
        let d = match &form {
            Form::Out128(_) | Form::MovssOut | Form::HalfOut(_) => reg(1),
            _ => reg(0),
        };
        let Some(d) = d else { return false };
        let src = if mem { None } else { reg(1) };
        if !mem && src.is_none() && !matches!(form, Form::Out128(_) | Form::MovssOut) {
            return false;
        }
        let out_reg = if mem { None } else { reg(0) };
        let mut slow = Vec::new();
        // `v1` = the source operand: a register, or 16, 8 or 4 bytes.
        let source = |g: &mut Self, slow: &mut Vec<usize>, scalar: bool| match (src, ea) {
            (Some(s), _) => g.xmm_load(1, s),
            (None, Some(ea)) => {
                g.addr(&ea, 1);
                if scalar {
                    slow.extend(g.load_in_place(32));
                    g.a.word(0x1E27_0001); // fmov s1, w0
                } else {
                    g.in_place(16, false, true, slow);
                    g.a.word(0x3CE0_6800 | 12 << 16 | RAM << 5 | 1); // ldr q1, [x23, x12]
                }
            }
            (None, None) => unreachable!("an SSE source is a register or memory"),
        };
        match form {
            Form::In128(aligned) => {
                match (src, ea) {
                    (Some(s), _) => self.xmm_load(1, s),
                    (None, Some(ea)) => {
                        self.addr(&ea, 1);
                        self.in_place(16, false, aligned, &mut slow);
                        self.a.word(0x3CE0_6800 | 12 << 16 | RAM << 5 | 1);
                    }
                    (None, None) => return false,
                }
                self.xmm_store(1, d);
            }
            Form::Out128(aligned) => match (out_reg, ea) {
                (Some(r), _) => {
                    self.xmm_load(1, d);
                    self.xmm_store(1, r);
                }
                (None, Some(ea)) => {
                    self.xmm_load(0, d);
                    self.addr(&ea, 1);
                    self.in_place(16, true, aligned, &mut slow);
                    self.a.word(0x3CA0_6800 | 12 << 16 | RAM << 5); // str q0, [x23, x12]
                }
                (None, None) => return false,
            },
            Form::MovssIn => {
                if let Some(ea) = ea {
                    self.addr(&ea, 1);
                    slow.extend(self.load_in_place(32));
                    self.a.word(0x1E27_0000); // fmov s0, w0: the other lanes 0
                } else {
                    let Some(s) = src else { return false };
                    self.xmm_load(0, d);
                    self.xmm_load(1, s);
                    self.a.word(0x6E04_0420); // mov v0.s[0], v1.s[0]
                }
                self.xmm_store(0, d);
            }
            Form::MovssOut => match (out_reg, ea) {
                (Some(r), _) => {
                    self.xmm_load(0, r);
                    self.xmm_load(1, d);
                    self.a.word(0x6E04_0420);
                    self.xmm_store(0, r);
                }
                (None, Some(ea)) => {
                    self.xmm_load(0, d);
                    self.a.word(0x1E26_0002); // fmov w2, s0
                    self.addr(&ea, 1);
                    slow.extend(self.store_in_place(32));
                }
                (None, None) => return false,
            },
            Form::HalfIn(h) => {
                let Some(ea) = ea else { return false };
                self.addr(&ea, 1);
                self.in_place(8, false, false, &mut slow);
                self.a.word(0xFC60_6800 | 12 << 16 | RAM << 5 | 1); // ldr d1, [x23, x12]
                self.xmm_load(0, d);
                self.a.word(0x6E08_0420 | h << 20); // mov v0.d[h], v1.d[0]
                self.xmm_store(0, d);
            }
            Form::HalfOut(h) => {
                let Some(ea) = ea else { return false };
                self.xmm_load(0, d);
                if h == 1 {
                    self.a.word(0x6E08_4400); // mov v0.d[0], v0.d[1]
                }
                self.addr(&ea, 1);
                self.in_place(8, true, false, &mut slow);
                self.a.word(0xFC20_6800 | 12 << 16 | RAM << 5); // str d0, [x23, x12]
            }
            Form::Shufps(imm) => {
                source(self, &mut slow, false);
                self.xmm_load(0, d);
                for k in 0..4u32 {
                    let from = if k < 2 { 0 } else { 1 };
                    let j = (imm >> (2 * k)) & 3;
                    // mov v2.s[k], vFrom.s[j]
                    self.a.word(0x6E00_0400 | (k << 3 | 4) << 16 | (j << 2) << 11 | from << 5 | 2);
                }
                self.xmm_store(2, d);
            }
            Form::Arith(op, scalar) => {
                source(self, &mut slow, scalar);
                self.xmm_load(0, d);
                self.a.word(op);
                for w in SSE_NAN_RULES {
                    self.a.word(w);
                }
                self.a.ldr_w(9, 19, self.o.mxcsr);
                let no_ftz = self.a.tbz_w(9, 15);
                for w in SSE_FTZ {
                    self.a.word(w);
                }
                let here = self.a.pos();
                self.a.patch(no_ftz, here);
                if scalar {
                    self.a.word(0x6E04_0440); // mov v0.s[0], v2.s[0]
                    self.xmm_store(0, d);
                } else {
                    self.xmm_store(2, d);
                }
            }
            Form::Bits(op) => {
                source(self, &mut slow, false);
                self.xmm_load(0, d);
                self.a.word(op);
                self.xmm_store(2, d);
            }
        }
        if !slow.is_empty() {
            let over = self.a.b();
            let here = self.a.pos();
            for at in slow {
                self.a.patch(at, here);
            }
            self.handler(i);
            let here = self.a.pos();
            self.a.patch(over, here);
        }
        true
    }

    /// `MOVS` and `STOS`, with or without `REP`, as `exec`'s `string`
    /// does them: element by element, each one's load, store and register
    /// updates done before the next begins. Elements whose accesses are
    /// in place run here, at most [`STRING_RUN`] of them; at the first that
    /// is not, at a set direction flag, or with elements left after that,
    /// the handler goes on from the registers as they are, which is where
    /// the interpreter would be after the same elements. False (nothing
    /// emitted) for forms left to the handler: 16-bit addressing and a
    /// source through FS.
    fn string(&mut self, i: u32, u: &Uop) -> bool {
        let ins = &u.ins;
        let (bits, moves) = match ins.code() {
            C::Movsb_m8_m8 => (8, true),
            C::Movsw_m16_m16 => (16, true),
            C::Movsd_m32_m32 => (32, true),
            C::Stosb_m8_AL => (8, false),
            C::Stosw_m16_AX => (16, false),
            C::Stosd_m32_EAX => (32, false),
            _ => return false,
        };
        let a16 = (0..ins.op_count()).any(|k| {
            matches!(ins.op_kind(k), OpKind::MemorySegSI | OpKind::MemorySegDI | OpKind::MemoryESDI)
        });
        if a16 || ins.memory_segment() == Register::FS || ins.has_repne_prefix() {
            return false;
        }
        let rep = ins.has_rep_prefix();
        let n = bits / 8;
        let mut slow = Vec::new();
        self.a.ldr_w(9, 19, self.o.bits);
        slow.push(self.a.tbnz_w(9, crate::flags::DF.trailing_zeros()));
        let mut done = Vec::new();
        if rep {
            self.a.mov_w_imm(14, STRING_RUN);
        }
        let top = self.a.pos();
        if rep {
            self.a.ldr_w(15, 19, self.gpr(1));
            done.push(self.a.cbz_w(15));
        }
        if moves {
            self.a.ldr_w(1, 19, self.gpr(6));
            slow.extend(self.load_in_place(bits));
            self.a.mov_w(2, 0);
        } else {
            self.a.ldr_w(2, 19, self.gpr(0));
        }
        self.a.ldr_w(1, 19, self.gpr(7));
        slow.extend(self.store_in_place(bits));
        if moves {
            self.a.ldr_w(9, 19, self.gpr(6));
            self.a.add_w_imm(9, 9, n);
            self.a.str_w(9, 19, self.gpr(6));
        }
        self.a.ldr_w(9, 19, self.gpr(7));
        self.a.add_w_imm(9, 9, n);
        self.a.str_w(9, 19, self.gpr(7));
        if rep {
            self.a.sub_w_imm(15, 15, 1);
            self.a.str_w(15, 19, self.gpr(1));
            self.a.sub_w_imm(14, 14, 1);
            let again = self.a.cbnz_w(14);
            self.a.patch(again, top);
            // Elements left after a run: the handler's.
            self.a.ldr_w(15, 19, self.gpr(1));
            slow.push(self.a.cbnz_w(15));
        }
        let over = self.a.b();
        let here = self.a.pos();
        for at in slow {
            self.a.patch(at, here);
        }
        self.handler(i);
        let here = self.a.pos();
        self.a.patch(over, here);
        for at in done {
            self.a.patch(at, here);
        }
        true
    }

    /// `w0` = the `bits` (8, 16 or 32) at the address in `w1`, zero
    /// extended; returns from the block if the load stopped. RAM that write
    /// tracking has not closed is read in place, as `Mem::read` would;
    /// anything else is the helper's.
    fn load(&mut self, i: u32, bits: u32) {
        let slow = self.load_in_place(bits);
        let done = self.a.b();
        let here = self.a.pos();
        for at in slow {
            self.a.patch(at, here);
        }
        self.a.mov_x(0, 19);
        self.a.mov_w_imm(2, i);
        self.a.mov_w_imm(3, bits);
        self.call(H_LOAD);
        self.exit_if_stopped();
        let here = self.a.pos();
        self.a.patch(done, here);
    }

    /// Stores the low `bits` (8, 16 or 32) of `w2` at the address in `w1`;
    /// `x0` is then 0 or the helper's status, which the caller checks. RAM
    /// with no restriction and no decoded code on its page is written in
    /// place, as `Mem::write_n` would; anything else is the helper's.
    fn store(&mut self, i: u32, bits: u32) {
        let slow = self.store_in_place(bits);
        self.a.zero_x0();
        let done = self.a.b();
        let here = self.a.pos();
        for at in slow {
            self.a.patch(at, here);
        }
        self.a.mov_x(0, 19);
        self.uop_ptr(i, 3);
        self.a.mov_w_imm(4, i);
        self.a.mov_w_imm(5, bits);
        self.call(H_STORE);
        let here = self.a.pos();
        self.a.patch(done, here);
    }

    /// Runs instruction `i` by its handler.
    fn handler(&mut self, i: u32) {
        self.a.mov_x(0, 19);
        self.uop_ptr(i, 1);
        self.a.mov_w_imm(2, i);
        self.call(H_UOP);
        self.exit_if_status();
    }

    /// `w12 = w10 OP w11`; returns how the flags are recorded.
    fn alu(&mut self, op: u8) -> Op {
        match op {
            ADD => {
                self.a.add_w(12, 10, 11);
                Op::Add
            }
            SUB | CMP => {
                self.a.sub_w(12, 10, 11);
                Op::Sub
            }
            AND | TEST => {
                self.a.and_w(12, 10, 11);
                Op::Logic
            }
            OR => {
                self.a.orr_w(12, 10, 11);
                Op::Logic
            }
            _ => {
                self.a.eor_w(12, 10, 11);
                Op::Logic
            }
        }
    }

    /// Records a `size`-bit operation (`a` in `w10`, `b` in `w11`, the
    /// result in `w12`) as `Flags::lazy` does for every kind but INC and
    /// DEC ([`Gen::incdec`]).
    fn lazy(&mut self, kind: Op, size: u32) {
        // Stored flags give up their arithmetic bits.
        self.a.ldrb(13, 19, self.o.op);
        let lazy_already = self.a.cbnz_w(13);
        self.a.ldr_w(14, 19, self.o.bits);
        self.a.mov_w_imm(15, !ARITH);
        self.a.and_w(14, 14, 15);
        self.a.str_w(14, 19, self.o.bits);
        let here = self.a.pos();
        self.a.patch(lazy_already, here);
        self.a.mov_w_imm(13, kind as u32);
        self.a.strb(13, 19, self.o.op);
        self.a.mov_w_imm(13, size);
        self.a.str_w(13, 19, self.o.size);
        self.a.str_w(10, 19, self.o.a);
        self.a.str_w(11, 19, self.o.b);
        self.a.str_w(12, 19, self.o.res);
    }

    /// For a conditional jump or `SETcc` at `i` on condition `cc`, right after
    /// an instruction whose operands are still in registers: sets the host
    /// flags from them and returns the host condition equal to `cc`.
    ///
    /// After `SUB`/`CMP`, a host `cmp a, b` has the guest's ZF, SF and OF in
    /// Z, N and V, and the guest's CF inverted in C, so each guest condition
    /// but parity has a host one. After `ADD`, a host `cmn a, b` has Z, N, V
    /// and uninverted C (so B/AE swap HS/LO). After a logic operation the
    /// guest's CF and OF are 0 and ZF and SF the result's (`cmp res, #0`).
    /// After `INC`/`DEC`, `cmp res, #0` gives ZF and SF (E/NE/S/NS).
    fn host_cond(&mut self, i: u32, cc: u8) -> Option<u32> {
        let (at, kind) = self.operands?;
        if at + 1 != i {
            return None;
        }
        // Guest conditions O NO B AE E NE BE A S NS P NP L GE LE G as host
        // VS VC LO HS EQ NE LS HI MI PL - - LT GE LE GT.
        const HOST_SUB: [Option<u32>; 16] = [
            Some(6),
            Some(7),
            Some(3),
            Some(2),
            Some(0),
            Some(1),
            Some(9),
            Some(8),
            Some(4),
            Some(5),
            None,
            None,
            Some(11),
            Some(10),
            Some(13),
            Some(12),
        ];
        // For `cmn` (ADD): C is exact x86 CF (not inverted), so B=HS(2), AE=LO(3);
        // BE/A combine CF and ZF with uninverted C, so fall back for those two.
        const HOST_ADD: [Option<u32>; 16] = [
            Some(6),
            Some(7),
            Some(2),
            Some(3),
            Some(0),
            Some(1),
            None,
            None,
            Some(4),
            Some(5),
            None,
            None,
            Some(11),
            Some(10),
            Some(13),
            Some(12),
        ];
        let c = usize::from(cc & 15);
        match kind {
            Op::Sub => {
                let cond = HOST_SUB[c]?;
                self.a.cmp_w(10, 11);
                Some(cond)
            }
            Op::Logic => {
                let cond = HOST_SUB[c]?;
                self.a.cmp_w_imm(12, 0);
                Some(cond)
            }
            Op::Add => {
                let cond = HOST_ADD[c]?;
                self.a.cmn_w(10, 11);
                Some(cond)
            }
            Op::Inc | Op::Dec => {
                let cond = match c {
                    4 => 0, // E -> EQ
                    5 => 1, // NE -> NE
                    8 => 4, // S -> MI
                    9 => 5, // NS -> PL
                    _ => return None,
                };
                self.a.cmp_w_imm(12, 0);
                Some(cond)
            }
            _ => None,
        }
    }

    /// Evaluates ZF into `w0` (1 if zero flag is set, 0 otherwise) without
    /// calling `H_COND`.
    fn eval_zf_into_w0(&mut self) {
        self.a.ldrb(10, 19, self.o.op);
        let lazy = self.a.cbnz_w(10);
        // Op::Stored: ZF is bit 6 of `flags.bits`.
        self.a.ldr_w(10, 19, self.o.bits);
        self.a.word(0x5306_1940); // ubfx w0, w10, #6, #1
        let done = self.a.b();
        let lazy_pos = self.a.pos();
        self.a.patch(lazy, lazy_pos);
        // Lazy: ZF is `(res & (u32::MAX >> (32 - size))) == 0`.
        self.a.ldr_w(10, 19, self.o.res);
        self.a.ldr_w(11, 19, self.o.size);
        self.a.mov_w_imm(12, 32);
        self.a.sub_w(12, 12, 11);
        self.a.word(0x1280_000D); // movn w13, #0 (0xffff_ffff)
        self.a.word(0x1ACC_25AD); // lsr w13, w13, w12
        self.a.word(0x6A0D_015F); // tst w10, w13
        self.a.cset_w(0, 0); // cset w0, eq
        let here = self.a.pos();
        self.a.patch(done, here);
    }

    /// Loads CF (0 or 1) into `w0`, avoiding `H_CF` for Stored, Logic, Inc
    /// and Dec.
    fn load_cf_into_w0(&mut self) {
        self.a.ldrb(13, 19, self.o.op);
        let from_bits_0 = self.a.cbz_w(13);
        self.a.cmp_w_imm(13, Op::Logic as u32);
        let is_logic = self.a.b_cond(0); // b.eq
        self.a.cmp_w_imm(13, Op::Inc as u32);
        let from_bits_inc = self.a.b_cond(0); // b.eq
        self.a.cmp_w_imm(13, Op::Dec as u32);
        let from_bits_dec = self.a.b_cond(0); // b.eq
        self.a.mov_x(0, 19);
        self.call(H_CF);
        let done_call = self.a.b();
        let logic_pos = self.a.pos();
        self.a.patch(is_logic, logic_pos);
        self.a.mov_w_imm(0, 0);
        let done_logic = self.a.b();
        let bits_pos = self.a.pos();
        self.a.patch(from_bits_0, bits_pos);
        self.a.patch(from_bits_inc, bits_pos);
        self.a.patch(from_bits_dec, bits_pos);
        self.a.ldr_w(0, 19, self.o.bits);
        self.a.word(0x1200_0000); // and w0, w0, #1
        let here = self.a.pos();
        self.a.patch(done_call, here);
        self.a.patch(done_logic, here);
    }

    /// `x15` = the host address of the 32-bit operand at `ea` when it can
    /// be read and written in place (`in_place`); pushes the branches for
    /// anything else.
    fn rmw_addr(&mut self, ea: &Ea, slow: &mut Vec<usize>) {
        self.addr(ea, 1);
        self.in_place(4, true, false, slow);
        self.a.word(0x8B0C_02EF); // add x15, x23, x12
    }

    /// Runs the handler for instruction `i` from the branches in `slow`;
    /// the code emitted before them goes past it.
    fn or_handler(&mut self, i: u32, slow: Vec<usize>) {
        let over = self.a.b();
        let here = self.a.pos();
        for at in slow {
            self.a.patch(at, here);
        }
        self.handler(i);
        let here = self.a.pos();
        self.a.patch(over, here);
    }

    /// `rm OP= r` or `rm OP= imm` (`form` 1 or 2) with `rm` in memory, as
    /// the handler does it: the load, the store and the flags all happen
    /// in place, or the handler does the instruction.
    fn alu_mem(&mut self, i: u32, u: &Uop, op: u8, form: u8) {
        let mut slow = Vec::new();
        self.rmw_addr(&u.ea, &mut slow);
        self.a.word(0xB940_01EA); // ldr w10, [x15]
        if form == 2 {
            self.a.mov_w_imm(11, u.imm);
        } else {
            self.a.ldr_w(11, 19, self.gpr(u.r));
        }
        let kind = self.alu(op);
        self.a.word(0xB900_01EC); // str w12, [x15]
        self.lazy(kind, 32);
        self.or_handler(i, slow);
    }

    /// `INC`/`DEC` of a doubleword in memory, as [`Gen::incdec`] does it
    /// for a register.
    fn incdec_mem(&mut self, i: u32, u: &Uop, inc: bool) {
        self.load_cf_into_w0();
        self.a.word(0x2A00_03E3); // mov w3, w0
        let mut slow = Vec::new();
        self.rmw_addr(&u.ea, &mut slow);
        self.a.word(0xB940_01EA); // ldr w10, [x15]
        if inc {
            self.a.add_w_imm(12, 10, 1);
        } else {
            self.a.sub_w_imm(12, 10, 1);
        }
        self.a.word(0xB900_01EC); // str w12, [x15]
        self.a.ldr_w(14, 19, self.o.bits);
        self.a.mov_w_imm(15, !ARITH);
        self.a.and_w(14, 14, 15);
        self.a.orr_w(14, 14, 3);
        self.a.str_w(14, 19, self.o.bits);
        self.a.mov_w_imm(13, if inc { Op::Inc } else { Op::Dec } as u32);
        self.a.strb(13, 19, self.o.op);
        self.a.mov_w_imm(13, 32);
        self.a.str_w(13, 19, self.o.size);
        self.a.mov_w_imm(11, 1);
        self.a.str_w(10, 19, self.o.a);
        self.a.str_w(11, 19, self.o.b);
        self.a.str_w(12, 19, self.o.res);
        self.or_handler(i, slow);
    }

    /// 32-bit `ADC` and `SBB` as `exec`'s `alu` does them: the carry the
    /// flags hold, then every arithmetic flag computed and stored. The
    /// destination is a register or memory written in place (else the
    /// handler); the source a register, an immediate or memory read in
    /// place. False (nothing emitted) for other forms.
    fn carry_alu(&mut self, i: u32, u: &Uop) -> bool {
        let ins = &u.ins;
        let sub = match ins.mnemonic() {
            Mnemonic::Adc => false,
            Mnemonic::Sbb => true,
            _ => return false,
        };
        if !matches!(
            ins.code(),
            C::Adc_rm32_r32
                | C::Adc_r32_rm32
                | C::Adc_rm32_imm8
                | C::Adc_rm32_imm32
                | C::Adc_EAX_imm32
                | C::Sbb_rm32_r32
                | C::Sbb_r32_rm32
                | C::Sbb_rm32_imm8
                | C::Sbb_rm32_imm32
                | C::Sbb_EAX_imm32
        ) {
            return false;
        }
        let ea = (0..ins.op_count()).any(|k| ins.op_kind(k) == OpKind::Memory);
        let ea = if ea {
            match ea_of(ins) {
                Some(e) => Some(e),
                None => return false,
            }
        } else {
            None
        };
        let dst_mem = ins.op_kind(0) == OpKind::Memory;
        let dst = if dst_mem { None } else { gpr32(ins.op_register(0)) };
        if !dst_mem && dst.is_none() {
            return false;
        }
        // The source: a register, an immediate, or memory.
        enum Src {
            Reg(u8),
            Imm(u32),
            Mem,
        }
        let src = match ins.op_kind(1) {
            OpKind::Register => match gpr32(ins.op_register(1)) {
                Some(r) => Src::Reg(r),
                None => return false,
            },
            OpKind::Memory => Src::Mem,
            _ => Src::Imm(ins.immediate(1) as u32),
        };
        self.a.mov_x(0, 19);
        self.call(H_CF);
        self.a.word(0x2A00_03E3); // mov w3, w0
        let mut slow = Vec::new();
        if let (Src::Mem, Some(e)) = (&src, &ea) {
            self.addr(e, 1);
            slow.extend(self.load_in_place(32));
            self.a.mov_w(11, 0);
        }
        match dst {
            Some(r) => self.a.ldr_w(10, 19, self.gpr(r)),
            None => {
                let Some(e) = &ea else { return false };
                self.rmw_addr(e, &mut slow);
                self.a.word(0xB940_01EA); // ldr w10, [x15]
            }
        }
        match src {
            Src::Reg(r) => self.a.ldr_w(11, 19, self.gpr(r)),
            Src::Imm(v) => self.a.mov_w_imm(11, v),
            Src::Mem => {}
        }
        let words: &[u32] = if sub {
            &[
                0x4B0B_014C, // sub w12, w10, w11
                0x4B03_018C, // sub w12, w12, w3
                0x8B03_016D, // add x13, x11, x3
                0xEB0D_015F, // cmp x10, x13
                0x1A9F_27EE, // cset w14, lo: CF
            ]
        } else {
            &[
                0x0B0B_014C, // add w12, w10, w11
                0x0B03_018C, // add w12, w12, w3
                0x8B0B_014D, // add x13, x10, x11
                0x8B03_01AD, // add x13, x13, x3
                0xD360_FDAE, // lsr x14, x13, #32: CF
            ]
        };
        for &w in words {
            self.a.word(w);
        }
        // The result first: the flags below take x15.
        match dst {
            Some(r) => self.a.str_w(12, 19, self.gpr(r)),
            None => self.a.word(0xB900_01EC), // str w12, [x15]
        }
        for w in [
            0x7100_019F, // cmp w12, #0
            0x1A9F_17ED, // cset w13, eq
            0x2A0D_19CE, // orr w14, w14, w13, lsl #6: ZF
            0x531F_7D8D, // lsr w13, w12, #31
            0x2A0D_1DCE, // orr w14, w14, w13, lsl #7: SF
            0x4A0B_014D, // eor w13, w10, w11
            0x4A0C_01AD, // eor w13, w13, w12
            0x121C_01AD, // and w13, w13, #0x10
            0x2A0D_01CE, // orr w14, w14, w13: AF
            0x1200_1D8D, // and w13, w12, #0xff
            0x4A4D_11AD, // eor w13, w13, w13, lsr #4
            0x4A4D_09AD, // eor w13, w13, w13, lsr #2
            0x4A4D_05AD, // eor w13, w13, w13, lsr #1
            0x1200_01AD, // and w13, w13, #1
            0x5200_01AD, // eor w13, w13, #1
            0x2A0D_09CE, // orr w14, w14, w13, lsl #2: PF
        ] {
            self.a.word(w);
        }
        let of: [u32; 2] = if sub {
            [0x4A0B_014D, 0x4A0C_014F] // eor w13, w10, w11; eor w15, w10, w12
        } else {
            [0x4A0C_014D, 0x4A0C_016F] // eor w13, w10, w12; eor w15, w11, w12
        };
        for w in of.into_iter().chain([
            0x0A0F_01AD, // and w13, w13, w15
            0x531F_7DAD, // lsr w13, w13, #31
            0x2A0D_2DCE, // orr w14, w14, w13, lsl #11: OF
        ]) {
            self.a.word(w);
        }
        // As `Flags::set_arith` stores them.
        self.a.ldr_w(13, 19, self.o.bits);
        self.a.mov_w_imm(15, !ARITH);
        self.a.and_w(13, 13, 15);
        self.a.orr_w(13, 13, 14);
        self.a.str_w(13, 19, self.o.bits);
        self.a.strb(31, 19, self.o.op);
        if !slow.is_empty() {
            self.or_handler(i, slow);
        }
        true
    }

    /// `CDQ`: EDX = EAX's sign.
    fn cdq(&mut self, u: &Uop) -> bool {
        if u.ins.code() != C::Cdq {
            return false;
        }
        self.a.ldr_w(9, 19, self.gpr(0));
        self.a.word(0x131F_7D29); // asr w9, w9, #31
        self.a.str_w(9, 19, self.gpr(2));
        true
    }

    /// `INC`/`DEC` of a register: the carry is kept (read from the flags as
    /// they are, before anything changes them), the rest recorded as
    /// `Flags::lazy` records them.
    fn incdec(&mut self, i: u32, r: u8, inc: bool) {
        self.load_cf_into_w0();
        self.a.ldr_w(14, 19, self.o.bits);
        self.a.mov_w_imm(15, !ARITH);
        self.a.and_w(14, 14, 15);
        self.a.orr_w(14, 14, 0);
        self.a.str_w(14, 19, self.o.bits);
        self.a.ldr_w(10, 19, self.gpr(r));
        if inc {
            self.a.add_w_imm(12, 10, 1);
        } else {
            self.a.sub_w_imm(12, 10, 1);
        }
        self.a.str_w(12, 19, self.gpr(r));
        let kind = if inc { Op::Inc } else { Op::Dec };
        self.a.mov_w_imm(13, kind as u32);
        self.a.strb(13, 19, self.o.op);
        self.a.mov_w_imm(13, 32);
        self.a.str_w(13, 19, self.o.size);
        self.a.mov_w_imm(11, 1);
        self.a.str_w(10, 19, self.o.a);
        self.a.str_w(11, 19, self.o.b);
        self.a.str_w(12, 19, self.o.res);
        self.operands = Some((i, kind));
    }

    /// `w0` = the zero-extended byte or word operand `rm` of instruction
    /// `i`: a register (an 8-bit one if `bits` is 8) or memory.
    fn rm_small(&mut self, i: u32, u: &Uop, bits: u32) {
        if u.rm == NONE {
            self.addr(&u.ea, 1);
            self.load(i, bits);
        } else if bits == 8 {
            self.a.ldrb(0, 19, self.gpr8(u.rm));
        } else {
            self.a.ldrh(0, 19, self.gpr(u.rm));
        }
    }

    /// Offsets of MMX register `m`'s fields: its double, its exact
    /// significand, sign-exponent word and exact flag.
    fn mm_f(&self, m: u8) -> u32 {
        self.o.st + FPR * u32::from(m) + offset_of!(crate::f80::Fpr, f) as u32
    }
    fn mm_mant(&self, m: u8) -> u32 {
        self.o.st + FPR * u32::from(m) + offset_of!(crate::f80::Fpr, mant) as u32
    }
    fn mm_se(&self, m: u8) -> u32 {
        self.o.st + FPR * u32::from(m) + offset_of!(crate::f80::Fpr, se) as u32
    }
    fn mm_exact(&self, m: u8) -> u32 {
        self.o.st + FPR * u32::from(m) + offset_of!(crate::f80::Fpr, has_exact) as u32
    }

    /// What every MMX instruction does to the x87 state: TOP = 0, every
    /// register valid (`simd::mmx_enter`).
    fn mmx_enter(&mut self) {
        self.a.str_w(31, 19, self.o.top);
        self.a.mov_w_imm(11, 0xFF);
        self.a.strb(11, 19, self.o.valid);
    }

    /// Writes `x14` to MMX register `m` as `simd::set_mm` does: the exact
    /// significand, the exponent field all ones (sign set), and the double
    /// `F80::to_f64` gives for that: -infinity when the fraction is 0, else
    /// a quiet NaN with the fraction's top 51 bits.
    fn mm_write(&mut self, m: u8) {
        self.a.word(0xD34B_F9CA); // ubfx x10, x14, #11, #52
        self.a.word(0xB24D_314A); // orr x10, x10, #0xfff8000000000000
        self.a.word(0xD2FF_FE0B); // movz x11, #0xfff0, lsl #48
        self.a.word(0xF240_F9DF); // tst x14, #0x7fffffffffffffff
        self.a.word(0x9A8B_114A); // csel x10, x10, x11, ne
        self.a.str_x(10, 19, self.mm_f(m));
        self.a.str_x(14, 19, self.mm_mant(m));
        self.a.mov_w_imm(11, 0xFFFF);
        self.a.strh(11, 19, self.mm_se(m));
        self.a.mov_w_imm(11, 1);
        self.a.strb(11, 19, self.mm_exact(m));
    }

    /// `d1` = the 64 bits at the address in `w1`; returns from the block if
    /// the load stopped. As [`Gen::load`], with [`h_load64`] for the rest.
    fn load64(&mut self, i: u32) {
        let mut slow = self.translate(PTE_READ, 8);
        slow.push(self.a.tbnz_w(13, 1));
        self.a.add_x_lsl12(12, 9, 12);
        self.a.ldr_d_idx(1, RAM, 12);
        let done = self.a.b();
        let here = self.a.pos();
        for at in slow {
            self.a.patch(at, here);
        }
        self.a.mov_x(0, 19);
        self.a.mov_w_imm(2, i);
        self.call(H_LOAD64);
        self.exit_if_stopped();
        self.a.ldr_d(1, 19, self.o.tmp);
        let here = self.a.pos();
        self.a.patch(done, here);
    }

    /// Stores `x2` at the address in `w1`; `x0` is then 0 or the helper's
    /// status. As [`Gen::store`], with [`h_store64`] for the rest.
    fn store64(&mut self, i: u32) {
        let mut slow = self.translate(PTE_WRITE, 8);
        slow.push(self.a.cbnz_w(13));
        self.a.ldrb_idx(13, CODE, 12);
        slow.push(self.a.cbnz_w(13));
        self.a.add_x_lsl12(12, 9, 12);
        self.a.str_x_idx(2, RAM, 12);
        self.a.zero_x0();
        let done = self.a.b();
        let here = self.a.pos();
        for at in slow {
            self.a.patch(at, here);
        }
        self.a.mov_x(0, 19);
        self.uop_ptr(i, 3);
        self.a.mov_w_imm(4, i);
        self.call(H_STORE64);
        let here = self.a.pos();
        self.a.patch(done, here);
    }

    /// Emits MMX instruction `i` with NEON and in-place register access, if
    /// it is a form this covers; false (nothing emitted) if not. An MMX
    /// register it reads that holds an x87 value rather than exact bits
    /// sends the instruction to its handler, which converts it.
    fn mmx(&mut self, i: u32, u: &Uop) -> bool {
        let ins = &u.ins;
        let code = ins.code();
        let mem = ins.op_count() > 1 && ins.op_kind(1) == OpKind::Memory
            || ins.op_kind(0) == OpKind::Memory;
        let ea = if mem {
            match ea_of(ins) {
                Some(ea) => Some(ea),
                None => return false,
            }
        } else {
            None
        };
        // What the form reads and writes: (registers read, emitter).
        enum Form {
            Binary(&'static [u32], u8, Option<u8>),
            Shift(u8, u32, u8, u32),
            MovdIn(u8),
            MovdOut(u8),
            MovqIn(u8, Option<u8>),
            MovqOut(u8),
            /// `pextrw r32, mm, imm8`: source, word, destination.
            Pextrw(u8, u32, u8),
            Emms,
        }
        let form = if let Some(words) = mmx_words(code) {
            let Some(d) = mm_reg(ins.op_register(0)) else { return false };
            let s = if mem {
                None
            } else {
                match mm_reg(ins.op_register(1)) {
                    Some(s) => Some(s),
                    None => return false,
                }
            };
            Form::Binary(words, d, s)
        } else if let Some((w, kind)) = mmx_shift(code) {
            let Some(d) = mm_reg(ins.op_register(0)) else { return false };
            Form::Shift(d, w, kind, u32::from(ins.immediate8()))
        } else {
            match code {
                C::Movd_mm_rm32 => match mm_reg(ins.op_register(0)) {
                    Some(d) => Form::MovdIn(d),
                    None => return false,
                },
                C::Movd_rm32_mm => match mm_reg(ins.op_register(1)) {
                    Some(s) => Form::MovdOut(s),
                    None => return false,
                },
                C::Movq_mm_mmm64 => {
                    let Some(d) = mm_reg(ins.op_register(0)) else { return false };
                    if mem {
                        Form::MovqIn(d, None)
                    } else {
                        match mm_reg(ins.op_register(1)) {
                            Some(s) => Form::MovqIn(d, Some(s)),
                            None => return false,
                        }
                    }
                }
                C::Movq_mmm64_mm | C::Movntq_m64_mm => {
                    let Some(s) = mm_reg(ins.op_register(1)) else { return false };
                    if mem {
                        Form::MovqOut(s)
                    } else {
                        match mm_reg(ins.op_register(0)) {
                            Some(d) => Form::MovqIn(d, Some(s)),
                            None => return false,
                        }
                    }
                }
                C::Pextrw_r32_mm_imm8 => {
                    let (Some(s), Some(g)) =
                        (mm_reg(ins.op_register(1)), gpr32(ins.op_register(0)))
                    else {
                        return false;
                    };
                    Form::Pextrw(s, u32::from(ins.immediate8()) & 3, g)
                }
                C::Emms => Form::Emms,
                _ => return false,
            }
        };
        let reads: Vec<u8> = match &form {
            Form::Binary(_, d, s) => std::iter::once(*d).chain(*s).collect(),
            Form::Shift(d, ..) => vec![*d],
            Form::MovdOut(s)
            | Form::MovqOut(s)
            | Form::MovqIn(_, Some(s))
            | Form::Pextrw(s, ..) => vec![*s],
            Form::MovdIn(_) | Form::MovqIn(_, None) | Form::Emms => Vec::new(),
        };
        let mut inexact = Vec::new();
        for m in reads {
            self.a.ldrb(9, 19, self.mm_exact(m));
            inexact.push(self.a.cbz_w(9));
        }
        match form {
            Form::Binary(words, d, s) => {
                match (s, ea) {
                    (Some(s), _) => self.a.ldr_d(1, 19, self.mm_mant(s)),
                    (None, Some(ea)) => {
                        self.addr(&ea, 1);
                        self.load64(i);
                    }
                    (None, None) => unreachable!("a binary form reads a register or memory"),
                }
                self.a.ldr_d(0, 19, self.mm_mant(d));
                for &w in words {
                    self.a.word(w);
                }
                self.a.fmov_x_d(14, 0);
                self.mmx_enter();
                self.mm_write(d);
            }
            Form::Shift(d, w, kind, n) => {
                self.a.ldr_d(0, 19, self.mm_mant(d));
                match kind {
                    0 if n >= w => self.a.word(0x2F00_E400), // movi d0, #0
                    0 if n > 0 => self.a.shl_v0(w, n),
                    1 if n >= w => self.a.word(0x2F00_E400),
                    1 if n > 0 => self.a.shr_v0(w, n, false),
                    2 if n > 0 => self.a.shr_v0(w, n.min(w - 1), true),
                    _ => {}
                }
                self.a.fmov_x_d(14, 0);
                self.mmx_enter();
                self.mm_write(d);
            }
            Form::MovdIn(d) => {
                match ea {
                    Some(ea) => {
                        self.addr(&ea, 1);
                        self.load(i, 32);
                        self.a.mov_w(14, 0);
                    }
                    None => {
                        let Some(g) = gpr32(ins.op_register(1)) else { unreachable!() };
                        self.a.ldr_w(14, 19, self.gpr(g));
                    }
                }
                self.mmx_enter();
                self.mm_write(d);
            }
            Form::MovdOut(s) => {
                self.a.ldr_w(2, 19, self.mm_mant(s));
                self.mmx_enter();
                match ea {
                    Some(ea) => {
                        self.addr(&ea, 1);
                        self.store(i, 32);
                        self.exit_if_status();
                    }
                    None => {
                        let Some(g) = gpr32(ins.op_register(0)) else { unreachable!() };
                        self.a.str_w(2, 19, self.gpr(g));
                    }
                }
            }
            Form::MovqIn(d, s) => {
                match (s, ea) {
                    (Some(s), _) => self.a.ldr_x(14, 19, self.mm_mant(s)),
                    (None, Some(ea)) => {
                        self.addr(&ea, 1);
                        self.load64(i);
                        self.a.fmov_x_d(14, 1);
                    }
                    (None, None) => unreachable!("a load reads a register or memory"),
                }
                self.mmx_enter();
                self.mm_write(d);
            }
            Form::MovqOut(s) => {
                let Some(ea) = ea else { unreachable!() };
                self.a.ldr_x(2, 19, self.mm_mant(s));
                self.addr(&ea, 1);
                self.store64(i);
                // The interpreter enters MMX state once the store is done,
                // also when it changed code.
                self.exit_if_stopped();
                self.mmx_enter();
                self.exit_if_status();
            }
            Form::Pextrw(s, k, g) => {
                self.a.ldrh(2, 19, self.mm_mant(s) + 2 * k);
                self.mmx_enter();
                self.a.str_w(2, 19, self.gpr(g));
            }
            Form::Emms => {
                self.a.strb(31, 19, self.o.valid);
            }
        }
        if !inexact.is_empty() {
            let done = self.a.b();
            let here = self.a.pos();
            for at in inexact {
                self.a.patch(at, here);
            }
            self.handler(i);
            let here = self.a.pos();
            self.a.patch(done, here);
        }
        true
    }

    /// `wP` = the physical index of ST(i) and `xB` = the CPU's address plus
    /// 24 times it, so that `[xB, #st + field]` is that register's field.
    fn fp_phys(&mut self, i: u32, p: u32, base: u32) {
        self.a.ldr_w(p, 19, self.o.top);
        if i != 0 {
            self.a.add_w_imm(p, p, i);
        }
        self.a.word(0x1200_0800 | p << 5 | p); // and wP, wP, #7
        self.a.word(0x8B00_0400 | p << 16 | p << 5 | base); // add xB, xP, xP, lsl #1
        self.a.word(0x8B00_0C00 | base << 16 | 19 << 5 | base); // add xB, x19, xB, lsl #3
    }

    /// `w12` bit 0 = whether physical register `wP` is in use.
    fn fp_bit(&mut self, p: u32) {
        self.a.ldrb(12, 19, self.o.valid);
        self.a.word(0x1AC0_2400 | p << 16 | 12 << 5 | 12); // lsr w12, w12, wP
    }

    /// A branch taken if physical register `wP` is empty.
    fn fp_empty(&mut self, p: u32) -> usize {
        self.fp_bit(p);
        self.a.tbz_w(12, 0)
    }

    /// A branch taken if physical register `wP` is in use.
    fn fp_full(&mut self, p: u32) -> usize {
        self.fp_bit(p);
        self.a.tbnz_w(12, 0)
    }

    /// Marks physical register `wP` in use or empty.
    fn fp_mark(&mut self, p: u32, used: bool) {
        self.a.ldrb(12, 19, self.o.valid);
        self.a.mov_w_imm(13, 1);
        self.a.word(0x1AC0_2000 | p << 16 | 13 << 5 | 13); // lsl w13, w13, wP
        if used {
            self.a.orr_w(12, 12, 13);
        } else {
            self.a.word(0x0A2D_018C); // bic w12, w12, w13
        }
        self.a.strb(12, 19, self.o.valid);
    }

    /// The register at `xB` = `d0`, a result (no exact bits), as
    /// `Fpr::from_f64` makes it.
    fn fp_write(&mut self, base: u32) {
        self.a.str_d(0, base, self.o.st);
        self.a.str_x(31, base, self.o.st + 8);
        self.a.str_w(31, base, self.o.st + 16);
    }

    /// Copies the register at `xFrom` to `xTo`, exact bits and all.
    fn fp_copy(&mut self, from: u32, to: u32) {
        self.a.ldr_x(12, from, self.o.st);
        self.a.ldr_x(13, from, self.o.st + 8);
        self.a.ldr_w(15, from, self.o.st + 16);
        self.a.str_x(12, to, self.o.st);
        self.a.str_x(13, to, self.o.st + 8);
        self.a.str_w(15, to, self.o.st + 16);
    }

    /// Pops the stack: ST0 empty, TOP up by one.
    fn fp_pop(&mut self) {
        self.a.ldr_w(9, 19, self.o.top);
        self.fp_mark(9, false);
        self.a.add_w_imm(9, 9, 1);
        self.a.word(0x1200_0929); // and w9, w9, #7
        self.a.str_w(9, 19, self.o.top);
    }

    /// `d0` rounded to single when the control word's precision is single
    /// (`round_pc`).
    fn fp_round(&mut self) {
        self.a.ldrh(12, 19, self.o.fcw);
        self.a.word(0x7218_059F); // tst w12, #0x300
        let wide = self.a.b_cond(1); // b.ne
        self.a.word(0x1E62_4000); // fcvt s0, d0
        self.a.word(0x1E22_C000); // fcvt d0, s0
        let here = self.a.pos();
        self.a.patch(wide, here);
    }

    /// Emits x87 instruction `i`, or one of the forms with no effect, if it
    /// is a form this covers; false (nothing emitted) if not. Each form
    /// does what its handler in `x87` does, in the same order.
    #[expect(clippy::too_many_lines, reason = "one table of forms")]
    fn x87(&mut self, i: u32, u: &Uop) -> bool {
        use crate::x87::{FDIV, FDIVR, arith_form, st_index};
        let ins = &u.ins;
        let code = ins.code();
        let mem_ea = || {
            (ins.op_count() > 0 && ins.op_kind(0) == OpKind::Memory
                || ins.op_count() > 1 && ins.op_kind(1) == OpKind::Memory)
                .then(|| ea_of(ins))
                .flatten()
        };
        let has_mem = (0..ins.op_count()).any(|k| ins.op_kind(k) == OpKind::Memory);
        if has_mem && mem_ea().is_none() {
            return false;
        }
        // Branches to the handler, for what this leaves to the interpreter;
        // they are taken before anything changes.
        let mut slow = Vec::new();
        match code {
            _ if matches!(
                ins.mnemonic(),
                Mnemonic::Nop
                    | Mnemonic::Pause
                    | Mnemonic::Prefetchnta
                    | Mnemonic::Prefetcht0
                    | Mnemonic::Prefetcht1
                    | Mnemonic::Prefetcht2
                    | Mnemonic::Prefetchw
                    | Mnemonic::Prefetch
                    | Mnemonic::Sfence
                    | Mnemonic::Lfence
                    | Mnemonic::Mfence
                    | Mnemonic::Wait
            ) =>
            {
                return true;
            }
            _ if arith_form(code).is_some() => {
                let Some((op, form)) = arith_form(code) else { unreachable!() };
                let (d, src) = match form {
                    0 | 1 => (0, None),
                    2 => (0, Some(st_index(ins.op_register(1)))),
                    _ => (st_index(ins.op_register(0)), Some(0)),
                };
                self.fp_phys(d, 9, 10);
                slow.push(self.fp_empty(9));
                if let Some(s) = src {
                    self.fp_phys(s, 14, 11);
                    slow.push(self.fp_empty(14));
                }
                match (form, mem_ea()) {
                    (0, Some(ea)) => {
                        self.addr(&ea, 1);
                        self.load(i, 32);
                        self.a.word(0x1E27_0000); // fmov s0, w0
                        self.a.word(0x1E22_C001); // fcvt d1, s0
                    }
                    (1, Some(ea)) => {
                        self.addr(&ea, 1);
                        self.load64(i);
                    }
                    _ => {
                        let Some(s) = src else { return false };
                        self.fp_phys(s, 14, 11);
                        self.a.ldr_d(1, 11, self.o.st);
                    }
                }
                self.fp_phys(d, 9, 10);
                self.a.ldr_d(0, 10, self.o.st);
                let mut rare = Vec::new();
                if op == FDIV {
                    self.a.word(0x1E60_2028); // fcmp d1, #0.0
                    rare.push(self.a.b_cond(0));
                } else if op == FDIVR {
                    self.a.word(0x1E60_2008); // fcmp d0, #0.0
                    rare.push(self.a.b_cond(0));
                }
                self.a.word(match op {
                    0 => 0x1E61_2800, // fadd d0, d0, d1
                    1 => 0x1E61_0800, // fmul d0, d0, d1
                    2 => 0x1E61_3800, // fsub d0, d0, d1
                    3 => 0x1E60_3820, // fsub d0, d1, d0
                    4 => 0x1E61_1800, // fdiv d0, d0, d1
                    _ => 0x1E60_1820, // fdiv d0, d1, d0
                });
                self.a.word(0x1E60_2000); // fcmp d0, d0
                rare.push(self.a.b_cond(6)); // b.vs: a NaN
                self.fp_round();
                self.fp_write(10);
                let done = self.a.b();
                let here = self.a.pos();
                for at in rare {
                    self.a.patch(at, here);
                }
                self.a.mov_x(0, 19);
                self.a.mov_w_imm(1, op);
                self.a.mov_w_imm(2, d);
                self.a.word(0x9E66_0023); // fmov x3, d1
                self.call(H_FAPPLY);
                let here = self.a.pos();
                self.a.patch(done, here);
                if form == 4 {
                    self.fp_pop();
                }
            }
            C::Fld_m32fp | C::Fld_m64fp | C::Fild_m32int => {
                self.fp_phys(7, 9, 10);
                slow.push(self.fp_full(9));
                let Some(ea) = mem_ea() else { return false };
                self.addr(&ea, 1);
                if code == C::Fld_m64fp {
                    self.load64(i);
                    self.a.word(0x1E60_4020); // fmov d0, d1
                } else {
                    self.load(i, 32);
                    if code == C::Fild_m32int {
                        self.a.word(0x1E62_0000); // scvtf d0, w0
                    } else {
                        self.a.word(0x1E27_0000); // fmov s0, w0
                        self.a.word(0x1E22_C000); // fcvt d0, s0
                    }
                }
                self.fp_phys(7, 9, 10);
                self.fp_write(10);
                self.fp_mark(9, true);
                self.a.str_w(9, 19, self.o.top);
            }
            C::Fld1 | C::Fldz => {
                self.fp_phys(7, 9, 10);
                slow.push(self.fp_full(9));
                self.a.word(if code == C::Fld1 {
                    0x1E6E_1000 // fmov d0, #1.0
                } else {
                    0x2F00_E400 // movi d0, #0
                });
                self.fp_write(10);
                self.fp_mark(9, true);
                self.a.str_w(9, 19, self.o.top);
            }
            C::Fld_sti => {
                self.fp_phys(st_index(ins.op_register(0)), 14, 11);
                slow.push(self.fp_empty(14));
                self.fp_phys(7, 9, 10);
                slow.push(self.fp_full(9));
                self.fp_copy(11, 10);
                self.fp_mark(9, true);
                self.a.str_w(9, 19, self.o.top);
            }
            C::Fst_m32fp | C::Fstp_m32fp | C::Fst_m64fp | C::Fstp_m64fp => {
                self.fp_phys(0, 9, 10);
                slow.push(self.fp_empty(9));
                self.a.ldr_d(0, 10, self.o.st);
                let Some(ea) = mem_ea() else { return false };
                let single = matches!(code, C::Fst_m32fp | C::Fstp_m32fp);
                if single {
                    self.a.word(0x1E62_4000); // fcvt s0, d0
                    self.a.word(0x1E26_0002); // fmov w2, s0
                } else {
                    self.a.word(0x9E66_0002); // fmov x2, d0
                }
                self.addr(&ea, 1);
                if single {
                    self.store(i, 32);
                } else {
                    self.store64(i);
                }
                self.exit_if_stopped();
                if matches!(code, C::Fstp_m32fp | C::Fstp_m64fp) {
                    self.fp_pop();
                }
                self.exit_if_status();
            }
            C::Fst_sti | C::Fstp_sti => {
                self.fp_phys(0, 9, 10);
                slow.push(self.fp_empty(9));
                self.fp_phys(st_index(ins.op_register(0)), 14, 11);
                self.fp_copy(10, 11);
                self.fp_mark(14, true);
                if code == C::Fstp_sti {
                    self.fp_pop();
                }
            }
            C::Fcom_m32fp
            | C::Fcomp_m32fp
            | C::Fcom_m64fp
            | C::Fcomp_m64fp
            | C::Fcom_st0_sti
            | C::Fcomp_st0_sti
            | C::Fucom_st0_sti
            | C::Fucomp_st0_sti => {
                self.fp_phys(0, 9, 10);
                slow.push(self.fp_empty(9));
                let reg = !has_mem;
                if reg {
                    self.fp_phys(st_index(ins.op_register(1)), 14, 11);
                    slow.push(self.fp_empty(14));
                    self.a.ldr_d(1, 11, self.o.st);
                } else {
                    let Some(ea) = mem_ea() else { return false };
                    self.addr(&ea, 1);
                    if matches!(code, C::Fcom_m32fp | C::Fcomp_m32fp) {
                        self.load(i, 32);
                        self.a.word(0x1E27_0000); // fmov s0, w0
                        self.a.word(0x1E22_C001); // fcvt d1, s0
                    } else {
                        self.load64(i);
                    }
                    self.fp_phys(0, 9, 10);
                }
                self.a.ldr_d(0, 10, self.o.st);
                self.a.word(0x1E61_2000); // fcmp d0, d1
                // C3 C2 C0 as `fcompare` sets them: greater 000, less 001,
                // equal 100, unordered 111.
                let mut done = Vec::new();
                self.a.mov_w_imm(11, 0);
                done.push(self.a.b_cond(12)); // b.gt
                self.a.mov_w_imm(11, 0x100);
                done.push(self.a.b_cond(4)); // b.mi
                self.a.mov_w_imm(11, 0x4000);
                done.push(self.a.b_cond(0)); // b.eq
                self.a.mov_w_imm(11, 0x4500);
                let here = self.a.pos();
                for at in done {
                    self.a.patch(at, here);
                }
                self.a.ldrh(12, 19, self.o.fsw);
                self.a.mov_w_imm(13, 0x4700);
                self.a.word(0x0A2D_018C); // bic w12, w12, w13
                self.a.word(0x2A0B_018C); // orr w12, w12, w11
                self.a.strh(12, 19, self.o.fsw);
                if matches!(
                    code,
                    C::Fcomp_m32fp | C::Fcomp_m64fp | C::Fcomp_st0_sti | C::Fucomp_st0_sti
                ) {
                    self.fp_pop();
                }
            }
            C::Fnstsw_AX => {
                self.a.ldrh(11, 19, self.o.fsw);
                self.a.mov_w_imm(12, 0x3800);
                self.a.word(0x0A2C_016B); // bic w11, w11, w12
                self.a.ldr_w(12, 19, self.o.top);
                self.a.word(0x2A0C_2D6B); // orr w11, w11, w12, lsl #11
                self.a.strh(11, 19, self.gpr(0));
            }
            C::Fxch_st0_sti => {
                self.fp_phys(0, 9, 10);
                slow.push(self.fp_empty(9));
                self.fp_phys(st_index(ins.op_register(1)), 14, 11);
                slow.push(self.fp_empty(14));
                self.a.ldr_x(2, 11, self.o.st);
                self.a.ldr_x(3, 11, self.o.st + 8);
                self.a.ldr_w(4, 11, self.o.st + 16);
                self.fp_copy(10, 11);
                self.a.str_x(2, 10, self.o.st);
                self.a.str_x(3, 10, self.o.st + 8);
                self.a.str_w(4, 10, self.o.st + 16);
                self.a.ldrh(12, 19, self.o.fsw);
                self.a.mov_w_imm(13, 0x200);
                self.a.word(0x0A2D_018C); // bic w12, w12, w13
                self.a.strh(12, 19, self.o.fsw);
            }
            C::Fchs | C::Fabs => {
                self.fp_phys(0, 9, 10);
                slow.push(self.fp_empty(9));
                self.a.ldr_d(0, 10, self.o.st);
                self.a.word(if code == C::Fchs { 0x1E61_4000 } else { 0x1E60_C000 }); // fneg/fabs d0, d0
                self.a.str_d(0, 10, self.o.st);
                // Exact bits keep their significand and change their sign.
                self.a.ldrb(12, 10, self.o.st + 18);
                let inexact = self.a.cbz_w(12);
                self.a.ldrh(12, 10, self.o.st + 16);
                self.a.word(if code == C::Fchs { 0x5211_018C } else { 0x1200_398C }); // eor #0x8000 / and #0x7fff
                self.a.strh(12, 10, self.o.st + 16);
                let here = self.a.pos();
                self.a.patch(inexact, here);
            }
            C::Fldcw_m2byte => {
                let Some(ea) = mem_ea() else { return false };
                self.addr(&ea, 1);
                self.load(i, 16);
                self.a.strh(0, 19, self.o.fcw);
            }
            C::Fnstcw_m2byte => {
                let Some(ea) = mem_ea() else { return false };
                self.a.ldrh(2, 19, self.o.fcw);
                self.addr(&ea, 1);
                self.store(i, 16);
                self.exit_if_status();
            }
            C::Mov_r8_imm8 => {
                let n = (ins.op_register(0) as u32).wrapping_sub(Register::AL as u32);
                if n > 7 {
                    return false;
                }
                self.a.mov_w_imm(9, u32::from(ins.immediate8()));
                self.a.strb(9, 19, self.gpr8(n as u8));
            }
            _ if matches!(ins.mnemonic(), m if is_setcc(m)) && !has_mem => {
                let n = (ins.op_register(0) as u32).wrapping_sub(Register::AL as u32);
                if n > 7 {
                    return false;
                }
                let cc = (ins.condition_code() as u32 - 1) as u8;
                if let Some(cond) = self.host_cond(i, cc) {
                    self.a.cset_w(0, cond);
                } else if cc == 4 || cc == 5 {
                    self.eval_zf_into_w0();
                    if cc == 5 {
                        self.a.word(0x5200_0000); // eor w0, w0, #1
                    }
                } else {
                    self.a.mov_x(0, 19);
                    self.a.mov_w_imm(1, u32::from(cc));
                    self.call(H_COND);
                }
                self.a.strb(0, 19, self.gpr8(n as u8));
            }
            _ => return false,
        }
        if !slow.is_empty() {
            let done = self.a.b();
            let here = self.a.pos();
            for at in slow {
                self.a.patch(at, here);
            }
            self.handler(i);
            let here = self.a.pos();
            self.a.patch(done, here);
        }
        true
    }

    /// ESP moves by 4: down (a push) or up.
    fn move_esp(&mut self, down: bool) {
        let esp = self.gpr(ESP);
        self.a.ldr_w(9, 19, esp);
        if down {
            self.a.sub_w_imm(9, 9, 4);
        } else {
            self.a.add_w_imm(9, 9, 4);
        }
        self.a.str_w(9, 19, esp);
    }

    /// Pushes `w2`: the store first, ESP once it has succeeded. `x0` is
    /// then 0 or [`ENDED`].
    fn push(&mut self, i: u32) {
        self.a.ldr_w(1, 19, self.gpr(ESP));
        self.a.sub_w_imm(1, 1, 4);
        self.store(i, 32);
        self.exit_if_stopped();
        self.move_esp(true);
    }

    /// Emits instruction `i`; returns whether control goes on to the next.
    fn uop(&mut self, i: u32, u: &Uop) -> bool {
        if self.x87(i, u) || self.string(i, u) {
            return true;
        }
        if !u.fast {
            if !self.mmx(i, u) && !self.sse(i, u) && !self.carry_alu(i, u) && !self.cdq(u) {
                self.handler(i);
            }
            return true;
        }
        let code = u.ins.code();
        let mem = u.rm == NONE;
        if let Some((op, form)) = alu_form(code) {
            let writes = op != CMP && op != TEST;
            if form == 0 {
                // r OP= rm
                if mem {
                    self.addr(&u.ea, 1);
                    self.load(i, 32);
                    self.a.mov_w(11, 0);
                } else {
                    self.a.ldr_w(11, 19, self.gpr(u.rm));
                }
                self.a.ldr_w(10, 19, self.gpr(u.r));
                let kind = self.alu(op);
                if writes {
                    self.a.str_w(12, 19, self.gpr(u.r));
                }
                self.lazy(kind, 32);
                self.operands = Some((i, kind));
                return true;
            }
            // rm OP= r, rm OP= imm
            if mem {
                if writes {
                    // Load, store and flags that must all take effect or
                    // none: in place, or else the handler's.
                    self.alu_mem(i, u, op, form);
                    return true;
                }
                self.addr(&u.ea, 1);
                self.load(i, 32);
                self.a.mov_w(10, 0);
            } else {
                self.a.ldr_w(10, 19, self.gpr(u.rm));
            }
            if form == 2 {
                self.a.mov_w_imm(11, u.imm);
            } else {
                self.a.ldr_w(11, 19, self.gpr(u.r));
            }
            let kind = self.alu(op);
            if writes {
                self.a.str_w(12, 19, self.gpr(u.rm));
            }
            self.lazy(kind, 32);
            self.operands = Some((i, kind));
            return true;
        }
        match code {
            _ if small_alu(code).is_some() => {
                let Some((op, bits, form)) = small_alu(code) else { unreachable!() };
                let writes = op != CMP && op != TEST;
                let (ld, st): (Access, Access) =
                    if bits == 8 { (Asm::ldrb, Asm::strb) } else { (Asm::ldrh, Asm::strh) };
                let reg = |g: &Self, r: u8| if bits == 8 { g.gpr8(r) } else { g.gpr(r) };
                if form == 0 {
                    // r OP= rm
                    self.rm_small(i, u, bits);
                    self.a.mov_w(11, 0);
                    let off = reg(self, u.r);
                    ld(&mut self.a, 10, 19, off);
                    let kind = self.alu(op);
                    if writes {
                        let off = reg(self, u.r);
                        st(&mut self.a, 12, 19, off);
                    }
                    self.lazy(kind, bits);
                } else if mem && writes {
                    // Load, store and flags that must all take effect or
                    // none: the handler's.
                    self.handler(i);
                } else {
                    self.rm_small(i, u, bits);
                    self.a.mov_w(10, 0);
                    if form == 1 {
                        let off = reg(self, u.r);
                        ld(&mut self.a, 11, 19, off);
                    } else {
                        self.a.mov_w_imm(11, u.imm & if bits == 8 { 0xFF } else { 0xFFFF });
                    }
                    let kind = self.alu(op);
                    if writes {
                        let off = reg(self, u.rm);
                        st(&mut self.a, 12, 19, off);
                    }
                    self.lazy(kind, bits);
                }
            }
            C::Shl_rm32_CL | C::Shr_rm32_CL | C::Sar_rm32_CL => {
                self.a.ldr_w(10, 19, self.gpr(u.rm));
                self.a.ldr_w(11, 19, self.gpr(1));
                self.a.word(0x1200_116B); // and w11, w11, #31
                let none = self.a.cbz_w(11);
                self.a.word(match code {
                    C::Shl_rm32_CL => 0x1ACB_214C, // lsl w12, w10, w11
                    C::Shr_rm32_CL => 0x1ACB_254C, // lsr w12, w10, w11
                    _ => 0x1ACB_294C,              // asr w12, w10, w11
                });
                self.a.str_w(12, 19, self.gpr(u.rm));
                let kind = match code {
                    C::Shl_rm32_CL => Op::Shl,
                    C::Shr_rm32_CL => Op::Shr,
                    _ => Op::Sar,
                };
                self.lazy(kind, 32);
                let here = self.a.pos();
                self.a.patch(none, here);
            }
            C::Neg_rm32 => {
                self.a.ldr_w(11, 19, self.gpr(u.rm));
                self.a.mov_w_imm(10, 0);
                self.a.sub_w(12, 10, 11);
                self.a.str_w(12, 19, self.gpr(u.rm));
                self.lazy(Op::Sub, 32);
                self.operands = Some((i, Op::Sub));
            }
            C::Not_rm32 => {
                self.a.ldr_w(9, 19, self.gpr(u.rm));
                self.a.word(0x2A29_03E9); // mvn w9, w9
                self.a.str_w(9, 19, self.gpr(u.rm));
            }
            C::Leaved => {
                self.a.ldr_w(1, 19, self.gpr(5));
                self.load(i, 32);
                self.a.ldr_w(9, 19, self.gpr(5));
                self.a.add_w_imm(9, 9, 4);
                self.a.str_w(9, 19, self.gpr(ESP));
                self.a.str_w(0, 19, self.gpr(5));
            }
            C::Push_rm32 => {
                if mem {
                    self.addr(&u.ea, 1);
                    self.load(i, 32);
                    self.a.mov_w(2, 0);
                } else {
                    self.a.ldr_w(2, 19, self.gpr(u.rm));
                }
                self.push(i);
                self.exit_if_status();
            }
            C::Jmp_rm32 | C::Call_rm32 => {
                // The target first: a load that faults changes nothing.
                if mem {
                    self.addr(&u.ea, 1);
                    self.load(i, 32);
                } else {
                    self.a.ldr_w(0, 19, self.gpr(u.rm));
                }
                if code == C::Jmp_rm32 {
                    self.a.str_w(0, 19, self.o.eip);
                    self.a.mov_w(9, 0);
                } else {
                    // Kept across the push, whose helper may be called.
                    self.a.str_w(0, 19, self.o.tmp);
                    self.a.mov_w_imm(2, u.next);
                    self.push(i);
                    self.a.ldr_w(9, 19, self.o.tmp);
                    self.a.str_w(9, 19, self.o.eip);
                    // A push that changed code goes back to the run loop.
                    self.exit_if_status();
                }
                self.finish();
                return false;
            }
            C::Mov_r8_rm8 | C::Mov_AL_moffs8 => {
                self.rm_small(i, u, 8);
                self.a.strb(0, 19, self.gpr8(u.r));
            }
            C::Mov_rm8_r8 | C::Mov_moffs8_AL | C::Mov_rm8_imm8 => {
                if code != C::Mov_rm8_imm8 {
                    self.a.ldrb(2, 19, self.gpr8(u.r));
                } else {
                    self.a.mov_w_imm(2, u.imm & 0xFF);
                }
                if mem {
                    self.addr(&u.ea, 1);
                    self.store(i, 8);
                    self.exit_if_status();
                } else {
                    self.a.strb(2, 19, self.gpr8(u.rm));
                }
            }
            C::Mov_r16_rm16 => {
                self.rm_small(i, u, 16);
                self.a.strh(0, 19, self.gpr(u.r));
            }
            C::Mov_rm16_r16 => {
                self.a.ldrh(2, 19, self.gpr(u.r));
                if mem {
                    self.addr(&u.ea, 1);
                    self.store(i, 16);
                    self.exit_if_status();
                } else {
                    self.a.strh(2, 19, self.gpr(u.rm));
                }
            }
            C::Movzx_r32_rm8 | C::Movsx_r32_rm8 | C::Movzx_r32_rm16 | C::Movsx_r32_rm16 => {
                let bits = if matches!(code, C::Movzx_r32_rm8 | C::Movsx_r32_rm8) { 8 } else { 16 };
                self.rm_small(i, u, bits);
                match code {
                    C::Movsx_r32_rm8 => self.a.sxtb_w(0, 0),
                    C::Movsx_r32_rm16 => self.a.sxth_w(0, 0),
                    _ => {}
                }
                self.a.str_w(0, 19, self.gpr(u.r));
            }
            C::Cmp_rm8_imm8
            | C::Cmp_rm8_imm8_82
            | C::Cmp_AL_imm8
            | C::Test_rm8_imm8
            | C::Test_rm8_imm8_F6r1
            | C::Test_AL_imm8 => {
                self.rm_small(i, u, 8);
                self.a.mov_w(10, 0);
                self.a.mov_w_imm(11, u.imm & 0xFF);
                let kind = if matches!(code, C::Cmp_rm8_imm8 | C::Cmp_rm8_imm8_82 | C::Cmp_AL_imm8)
                {
                    self.a.sub_w(12, 10, 11);
                    Op::Sub
                } else {
                    self.a.and_w(12, 10, 11);
                    Op::Logic
                };
                self.lazy(kind, 8);
            }
            C::Inc_r32 | C::Inc_rm32 | C::Dec_r32 | C::Dec_rm32 if !mem => {
                self.incdec(i, u.rm, matches!(code, C::Inc_r32 | C::Inc_rm32));
            }
            C::Inc_rm32 | C::Dec_rm32 => self.incdec_mem(i, u, code == C::Inc_rm32),
            C::Shl_rm32_imm8
            | C::Shl_rm32_1
            | C::Shr_rm32_imm8
            | C::Shr_rm32_1
            | C::Sar_rm32_imm8
            | C::Sar_rm32_1 => {
                // `fast` takes these only for a register and a count of 1
                // to 31.
                self.a.ldr_w(10, 19, self.gpr(u.rm));
                let kind = match code {
                    C::Shl_rm32_imm8 | C::Shl_rm32_1 => {
                        self.a.lsl_w_imm(12, 10, u.imm);
                        Op::Shl
                    }
                    C::Shr_rm32_imm8 | C::Shr_rm32_1 => {
                        self.a.lsr_w_imm(12, 10, u.imm);
                        Op::Shr
                    }
                    _ => {
                        self.a.asr_w_imm(12, 10, u.imm);
                        Op::Sar
                    }
                };
                self.a.str_w(12, 19, self.gpr(u.rm));
                self.a.mov_w_imm(11, u.imm);
                self.lazy(kind, 32);
            }
            C::Imul_r32_rm32 | C::Imul_r32_rm32_imm32 | C::Imul_r32_rm32_imm8 => {
                if mem {
                    self.addr(&u.ea, 1);
                    self.load(i, 32);
                    self.a.mov_w(10, 0);
                } else {
                    self.a.ldr_w(10, 19, self.gpr(u.rm));
                }
                if code == C::Imul_r32_rm32 {
                    self.a.ldr_w(11, 19, self.gpr(u.r));
                } else {
                    self.a.mov_w_imm(11, u.imm);
                }
                self.a.smull(12, 10, 11);
                // Truncated if the product is not its low half sign-extended.
                self.a.cmp_x_sxtw(12, 12);
                self.a.cset_w(10, 1);
                self.a.str_w(12, 19, self.gpr(u.r));
                self.lazy(Op::Mul, 32);
            }
            C::Mov_r32_imm32 => {
                self.a.mov_w_imm(9, u.imm);
                self.a.str_w(9, 19, self.gpr(u.r));
            }
            C::Mov_r32_rm32 | C::Mov_EAX_moffs32 => {
                if mem {
                    self.addr(&u.ea, 1);
                    self.load(i, 32);
                    self.a.str_w(0, 19, self.gpr(u.r));
                } else {
                    self.a.ldr_w(9, 19, self.gpr(u.rm));
                    self.a.str_w(9, 19, self.gpr(u.r));
                }
            }
            C::Mov_rm32_r32 | C::Mov_moffs32_EAX => {
                if mem {
                    self.addr(&u.ea, 1);
                    self.a.ldr_w(2, 19, self.gpr(u.r));
                    self.store(i, 32);
                    self.exit_if_status();
                } else {
                    self.a.ldr_w(9, 19, self.gpr(u.r));
                    self.a.str_w(9, 19, self.gpr(u.rm));
                }
            }
            C::Mov_rm32_imm32 => {
                if mem {
                    self.addr(&u.ea, 1);
                    self.a.mov_w_imm(2, u.imm);
                    self.store(i, 32);
                    self.exit_if_status();
                } else {
                    self.a.mov_w_imm(9, u.imm);
                    self.a.str_w(9, 19, self.gpr(u.rm));
                }
            }
            C::Lea_r32_m => {
                self.addr(&u.ea, 10);
                self.a.str_w(10, 19, self.gpr(u.r));
            }
            C::Push_r32 => {
                self.a.ldr_w(2, 19, self.gpr(u.r));
                self.push(i);
                self.exit_if_status();
            }
            C::Pushd_imm8 | C::Pushd_imm32 => {
                self.a.mov_w_imm(2, u.imm);
                self.push(i);
                self.exit_if_status();
            }
            C::Pop_r32 => {
                self.a.ldr_w(1, 19, self.gpr(ESP));
                self.load(i, 32);
                self.move_esp(false);
                self.a.str_w(0, 19, self.gpr(u.r));
            }
            C::Jmp_rel8_32 | C::Jmp_rel32_32 => {
                self.direct_exit(u.imm);
                return false;
            }
            C::Call_rel32_32 => {
                self.a.mov_w_imm(2, u.next);
                self.push(i);
                // A push that changed code goes back to the run loop, which
                // drops the blocks it changed, rather than chaining directly.
                let ok = self.a.cbz_x(0);
                self.set_eip(u.imm);
                let exit = self.a.b();
                self.exits.push(exit);
                let here = self.a.pos();
                self.a.patch(ok, here);
                self.direct_exit(u.imm);
                return false;
            }
            C::Retnd | C::Retnd_imm16 => {
                let esp = self.gpr(ESP);
                self.a.ldr_w(1, 19, esp);
                self.load(i, 32);
                self.a.str_w(0, 19, self.o.eip);
                self.a.ldr_w(9, 19, esp);
                self.a.mov_w_imm(10, 4 + u.imm);
                self.a.add_w(9, 9, 10);
                self.a.str_w(9, 19, esp);
                self.a.mov_w(9, 0);
                self.finish();
                return false;
            }
            _ if is_jcc(u.ins.mnemonic()) && u.ins.op0_kind() == OpKind::NearBranch32 => {
                let taken = if let Some(cond) = self.host_cond(i, u.r) {
                    // The flags of the instruction before, from its operands.
                    self.a.b_cond(cond)
                } else if u.r == 4 || u.r == 5 {
                    self.eval_zf_into_w0();
                    if u.r == 4 { self.a.cbnz_w(0) } else { self.a.cbz_w(0) }
                } else {
                    self.a.mov_x(0, 19);
                    self.a.mov_w_imm(1, u32::from(u.r));
                    self.call(H_COND);
                    self.a.cbnz_w(0)
                };
                self.direct_exit(u.next);
                let here = self.a.pos();
                self.a.patch(taken, here);
                self.direct_exit(u.imm);
                return false;
            }
            _ => self.handler(i),
        }
        true
    }
}

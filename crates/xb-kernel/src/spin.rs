//! Proof that the running thread is in a wait loop nothing but an interrupt,
//! another thread or a device can end.
//!
//! Titles wait for the next vertical blank, a worker's result or a flag an
//! interrupt handler sets by reading memory in a loop: Halo's main thread
//! compares a 64-bit count its vblank callback advances against a target, in
//! six instructions, for most of every frame. Run as it is, such a loop takes
//! a whole host core to compute nothing.
//!
//! [`prove_wait_loop`] interprets the guest's code from the state the thread
//! stopped in. If the code comes back to that state (the same instruction,
//! registers and flags) and stored nothing that stays on the way, the same
//! instructions will run again with the same result for as long as the
//! memory they read stays as it is: on the one processor a console has, only
//! an interrupt, another thread or a device changes that. The kernel then
//! waits on the host as it does for `HLT`, and proves the loop again before
//! every further wait, so a loop whose memory changed runs on.
//!
//! The interpreter knows the instructions such loops are made of (loads,
//! compares, branches, calls and the stack) and gives up on any other: an
//! unknown instruction is never a proof. What it allows of stores:
//!
//! * below the stack pointer the thread stopped with, anything. Nothing live
//!   is there (an interrupt's frame goes over it), and a load from there must
//!   find a byte the same walk stored;
//! * from there up to `STACK_ABOVE` over it, anything that is undone by the
//!   time the code is back: every byte has to be as it was at the start, as
//!   the registers have to (Direct3D's wait for a vertical blank counts a
//!   variable on the stack down from 400 between two looks);
//! * anywhere else in RAM, what is undone by the first time the code is back
//!   (a critical section taken and left in the loop changes its fields and
//!   puts them back). The thread is held at the start, so whatever runs
//!   meanwhile sees them as they are there, as it could at any time. A
//!   variable the loop leaves changed for a pass and changes back on the
//!   next is work others may see, and no proof.
//!
//! The console has one processor, so a `lock` prefix changes nothing.
//!
//! Device registers are not RAM, so a loop that polls one is never proven,
//! and neither is one that reads the time stamp counter. Of the kernel's
//! exports, the walk takes those whose effect it can say exactly:
//!
//! * `NtYieldExecution` while no other thread is ready: it returns
//!   STATUS_NO_YIELD_PERFORMED then and changes nothing the guest sees
//!   (Spikeout, Steel Battalion and Championship Bowling yield in a loop
//!   about 450,000 times a second);
//! * `NtWaitForSingleObjectEx` and `NtWaitForSingleObject` on a mutant the
//!   thread may take at once (it is free or the thread's): the wait returns
//!   at once and takes it, as `ke.rs` does, in the mutant's fields in RAM;
//! * `NtReleaseMutant`, which gives it back. A release that would wake a
//!   waiter, or let a thread of higher priority run, is no proof.
//!
//! So a mutant taken and given back in the loop leaves its fields as they
//! were, as any other memory has to be (Bink's scheduler in Halo's movies
//! takes one 57,000 times a second around its look at the clock).
//!
//! The kernel does not stake a session on the proof: a thread it holds is
//! run for real every `SPIN_RUN_EVERY` all the same, so a proof that is
//! wrong costs a pause and not the title.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use xb_cpu::{Regs, reg};

use crate::ke::{HDR_SIGNAL_STATE, MUTANT_OWNER, OBJ_MUTANT};

/// The arithmetic flags the interpreter computes and compares: CF, PF, ZF,
/// SF and OF. AF is left out: no instruction it knows reads it.
const FLAGS: u32 = CF | PF | ZF | SF | OF;
const CF: u32 = 1 << 0;
const PF: u32 = 1 << 2;
const ZF: u32 = 1 << 6;
const SF: u32 = 1 << 7;
const OF: u32 = 1 << 11;

/// Instructions walked before giving up. Halo's loop is six; a loop that
/// calls a small function to read its flag stays well under a hundred. Once
/// round Direct3D's wait for a vertical blank, with its delay, is about
/// 1,610 (Dead or Alive 3, Fuzion Frenzy).
const MAX_STEPS: u32 = 2048;

/// How far below the stack pointer the walk may store.
const STACK_ROOM: u32 = 1024;

/// How far over the stack pointer the walk may store what it undoes.
const STACK_ABOVE: u32 = 4096;

/// `NtYieldExecution`'s ordinal.
const NT_YIELD_EXECUTION: u32 = 238;

/// What `NtYieldExecution` returns with no other thread ready.
pub(crate) const STATUS_NO_YIELD_PERFORMED: u32 = 0x4000_0024;

/// What the prover needs of the machine.
pub(crate) struct Env<'a> {
    /// Copies guest RAM at an address into the buffer; `false` where no RAM
    /// is mapped (a device's registers, a free page).
    pub read: &'a dyn Fn(u32, &mut [u8]) -> bool,
    /// The kernel's entry addresses, `[start, end)`: code there is not guest
    /// code.
    pub trap: (u32, u32),
    /// No other thread is ready, of any priority: a yield finds none to give
    /// way to.
    pub alone: bool,
    /// The kernel's side of the exports the walk takes ([`KernelView`]).
    pub kernel: &'a dyn KernelView,
}

/// What the walk asks the kernel about its objects. Each answer is looked at
/// again when the proof is ([`Proof::holds`]).
pub(crate) trait KernelView {
    /// The dispatcher object a handle is waited on through, or 0.
    fn object(&self, handle: u32) -> u32;
    /// The running thread's ETHREAD.
    fn ethread(&self) -> u32;
    /// A thread waits on `object`.
    fn waited(&self, object: u32) -> bool;
    /// A ready thread has a higher priority than the running one: a signal
    /// would let it run.
    fn outranked(&self) -> bool;
    /// The running thread has an APC an alertable wait would run.
    fn apc_pending(&self) -> bool;
}

/// A kernel with no objects, for walks that call none (the tests).
#[cfg(test)]
pub(crate) struct NoObjects;

#[cfg(test)]
impl KernelView for NoObjects {
    fn object(&self, _handle: u32) -> u32 {
        0
    }
    fn ethread(&self) -> u32 {
        0
    }
    fn waited(&self, _object: u32) -> bool {
        false
    }
    fn outranked(&self) -> bool {
        false
    }
    fn apc_pending(&self) -> bool {
        false
    }
}

/// The exports the walk takes, by ordinal.
const NT_RELEASE_MUTANT: u32 = 221;
const NT_WAIT_FOR_SINGLE_OBJECT: u32 = 233;
const NT_WAIT_FOR_SINGLE_OBJECT_EX: u32 = 234;

/// Why a walk is no proof: the first thing it met that it cannot take for
/// nothing. What else stands in the way behind that is not known.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Why {
    /// It calls the kernel: the export's ordinal.
    Kernel(u32),
    /// It uses a device's register: the address.
    Device(u32),
    /// It uses an address with neither RAM nor a device.
    Unmapped(u32),
    /// It reads the time stamp counter.
    Clock,
    /// An instruction the interpreter does not know: the opcode (`0x0Fxx`
    /// for a two-byte one), and for a group the ModRM byte's `reg` field.
    Unknown(u32, u8),
    /// A store that changes memory elsewhere than on the stack.
    Store,
    /// Not walked: at DISPATCH_LEVEL or above.
    Irql,
    /// Not walked: interrupts are off.
    Masked,
    /// Not walked: no thread runs, or the guest is stopping.
    NoThread,
    /// A load from below the stack pointer of what the walk did not store,
    /// or code that is there or that the walk changed.
    Stale,
    /// Memory that it read changed during the walk.
    Changing,
    /// It uses a flag that an instruction before left undefined.
    Undefined,
    /// It came back to the same instruction, and never in the same state.
    Moved,
    /// It did not come back within `MAX_STEPS`.
    Long,
}

/// A walk that is no proof: why, and the instruction it ended at (for a
/// kernel call, the one that went there).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Miss {
    pub why: Why,
    pub at: u32,
}

impl std::fmt::Display for Why {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Kernel(n) => {
                let name = crate::exports::by_ordinal(n).map_or("?", |e| e.name);
                write!(f, "kernel {name}")
            }
            Self::Device(a) => write!(f, "device {a:08x}"),
            Self::Unmapped(a) => write!(f, "unmapped {a:08x}"),
            Self::Clock => f.write_str("rdtsc"),
            Self::Unknown(op, group) => write!(f, "opcode {op:02x}/{group}"),
            Self::Store => f.write_str("store"),
            Self::Irql => f.write_str("irql"),
            Self::Masked => f.write_str("masked"),
            Self::NoThread => f.write_str("no-thread"),
            Self::Stale => f.write_str("stale-stack"),
            Self::Changing => f.write_str("changing"),
            Self::Undefined => f.write_str("undefined-flag"),
            Self::Moved => f.write_str("moved"),
            Self::Long => f.write_str("long"),
        }
    }
}

/// What the census's samples said (`XBEMU_CENSUS=1`, [`crate::clock::Sampler`]).
/// They are about evenly spread over the time, so a count says how much of
/// it was spent somewhere. A sample that is no proof does not say that its
/// code waits.
#[derive(Default)]
pub(crate) struct SpinCensus {
    /// Samples in all.
    pub samples: u32,
    /// Of those, proven.
    pub proven: u32,
    /// The others: why, and where the walk ended or the thread was.
    pub misses: HashMap<(Why, u32), u32>,
    /// Walks of the kernel's own (not the samples'), and how long they took.
    pub looks: u32,
    /// See `looks`.
    pub look_ns: u64,
}

impl SpinCensus {
    /// Counts a walk.
    pub fn add<T>(&mut self, walk: Result<T, Miss>) {
        self.samples += 1;
        match walk {
            Ok(_) => self.proven += 1,
            Err(m) => *self.misses.entry((m.why, m.at)).or_default() += 1,
        }
    }

    /// The counts since the last call as a line, the most frequent first.
    pub fn take_line(&mut self) -> String {
        let c = std::mem::take(self);
        let mut misses: Vec<_> = c.misses.into_iter().collect();
        misses.sort_unstable_by_key(|&(k, n)| (std::cmp::Reverse(n), k));
        let mut line = format!("samples {} proven {}", c.samples, c.proven);
        line.push_str(&format!(" looks {} in {} us", c.looks, c.look_ns / 1000));
        for ((why, at), n) in misses {
            line.push_str(&format!(" | {n} {why} @{at:08x}"));
        }
        line
    }
}

/// A proof that can be looked at again. What a walk does follows from the
/// registers it starts with, the bytes it reads from RAM (its code among
/// them) and where RAM is mapped, and from nothing else. While these are
/// the same, so is the walk.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Proof {
    regs: Regs,
    /// Each byte that was read, in address order. One whose value made no
    /// difference has none: it only has to be RAM.
    read: Vec<(u32, Option<u8>)>,
    /// It yields: no other thread may be ready.
    yields: bool,
    /// The handles it waited on or released, and their objects then.
    handles: Vec<(u32, u32)>,
    /// It releases a mutant: no thread may wait on it, nor outrank this one.
    releases: Vec<u32>,
    /// It waits alertably: no APC may be pending.
    alertable: bool,
}

impl Proof {
    /// Whether the walk from `regs` would be the same now.
    pub fn holds(&self, regs: &Regs, env: &Env) -> bool {
        self.regs == *regs
            && (env.alone || !self.yields)
            && self.handles.iter().all(|&(h, o)| env.kernel.object(h) == o)
            && (self.releases.is_empty() || !env.kernel.outranked())
            && self.releases.iter().all(|&o| !env.kernel.waited(o))
            && !(self.alertable && env.kernel.apc_pending())
            && self.read.iter().all(|&(at, was)| {
                let mut b = [0u8];
                (env.read)(at, &mut b) && was.is_none_or(|was| was == b[0])
            })
    }
}

/// Device registers are from here up (`docs/architecture.md`).
const DEVICES: u32 = 0xFD00_0000;

/// Why an address that is not RAM ends the walk.
fn not_ram(a: u32) -> Why {
    if a >= DEVICES { Why::Device(a) } else { Why::Unmapped(a) }
}

/// Whether the code at `regs` comes back to the state it stopped in (the
/// same instruction, registers and flags) having changed nothing: a loop
/// that waits for something outside itself.
///
/// It has to be that state. A cycle further on is no reason to hold the
/// thread here: X2: Wolverine's Revenge counts 300 vertical blanks, each
/// waited for in a loop. Once one has come, the code leaves its loop, counts
/// and enters the next wait, which is a cycle. Held before all that, the
/// thread never counted and the title stayed at its legal screen. Run, it
/// stops in the next wait by itself.
///
/// A register, or the flags, may differ where the code replaces the value
/// before it uses it: that value makes no difference to what comes, and a
/// kick leaves whatever the way in left there. The stack pointer may not.
///
/// What the walk stored below the stack pointer need not be compared. It is
/// empty at the start, and a load from there finds only what the walk stored
/// before it: from the same state the same stores come first again. From the
/// pointer up, every byte has to be as it was: Tiger Woods calls one small
/// function twice in a row, where the registers are the same and only the
/// return address differs. The thread is held at the start, where nothing is
/// changed, so whatever runs meanwhile sees the stack as it can be there.
///
/// What is in the way otherwise is the error. It decides nothing: it is
/// counted (`SpinCensus`).
pub(crate) fn prove_wait_loop(regs: &Regs, env: &Env) -> Result<Proof, Miss> {
    let mut w = Walk::new(regs, env);
    let mut came_back = false;
    let mut before = regs.eip;
    for _ in 0..MAX_STEPS {
        let at = w.eip;
        w.insn = at;
        if let Err(why) = w.step() {
            // What stopped the walk, also with a store not undone yet: the
            // rest of the pass might undo it.
            let at = if matches!(why, Why::Kernel(_)) { before } else { at };
            return Err(Miss { why, at });
        }
        before = at;
        if w.eip == regs.eip {
            if let Some(at) = w.changed_outside() {
                // Not undone by the first time back.
                return Err(Miss { why: Why::Store, at });
            }
            if w.is_as_at_the_start(regs) {
                let miss = Miss { why: Why::Changing, at: regs.eip };
                let read = w.take_read().ok_or(miss)?;
                return Ok(Proof {
                    regs: *regs,
                    read,
                    yields: w.yields,
                    handles: w.handles,
                    releases: w.releases,
                    alertable: w.alertable,
                });
            }
            came_back = true;
        }
    }
    let miss = Miss { why: if came_back { Why::Moved } else { Why::Long }, at: regs.eip };
    Err(w.store_first(miss))
}

/// An operand a ModRM byte names.
#[derive(Clone, Copy)]
enum Rm {
    Reg(usize),
    Mem(u32),
}

/// The flags' bit in `Walk::used` and `Walk::replaced`.
const FLAGS_BIT: usize = 8;

/// A flag's bit if it is set.
fn flag(bit: u32, set: bool) -> u32 {
    if set { bit } else { 0 }
}

/// ZF, SF and PF of a result.
fn result_flags(res: u64, sign: u64) -> u32 {
    flag(ZF, res == 0)
        | flag(SF, res & sign != 0)
        | flag(PF, (res as u8).count_ones().is_multiple_of(2))
}

/// The instructions the interpreter knows with 16-bit operands. Byte forms
/// among them ignore the prefix, as on the processor.
fn has_16_bit_form(op: u8) -> bool {
    match op {
        0x00..=0x3F => op & 7 < 6,
        0x40..=0x4F | 0x80 | 0x81 | 0x83..=0x8B | 0x90 | 0xA0..=0xA3 | 0xA8 | 0xA9 => true,
        0xB0..=0xBF | 0xC0 | 0xC1 | 0xC6 | 0xC7 | 0xD0..=0xD3 | 0xF6 | 0xF7 | 0xFE | 0xFF => true,
        _ => false,
    }
}

struct Walk<'a> {
    /// The registers: through `rd` and `wr`, which note what is used.
    r: [u32; 8],
    eip: u32,
    fl: u32,
    /// The flags the last instructions left undefined: their bits in `fl`
    /// mean nothing.
    undef: u32,
    /// An undefined flag was used.
    used_undef: Cell<bool>,
    /// It went through `NtYieldExecution`.
    yields: bool,
    /// See [`Proof`].
    handles: Vec<(u32, u32)>,
    releases: Vec<u32>,
    alertable: bool,
    /// The instruction being walked, and the bytes outside the stack's
    /// window it changed, with the instruction that changed each first.
    insn: u32,
    outside: Vec<(u32, u32)>,
    /// The base of FS, and what the instruction's prefix adds to its
    /// memory operand's address (that, or zero).
    fs_base: u32,
    seg: u32,
    /// What the walk used as it was at the start, and what it replaced
    /// before using it: a bit a register, and [`FLAGS_BIT`].
    used: Cell<u16>,
    replaced: u16,
    env: &'a Env<'a>,
    /// The stack pointer at the start: stores below it are kept in `below`.
    top: u32,
    /// What was read from RAM, each time it was (see [`Proof`]).
    read: RefCell<Vec<(u32, Option<u8>)>>,
    /// The bytes stored below `top`, one entry an address, in address order
    /// (so two walks' stacks compare equal when they hold the same).
    below: Vec<(u32, u8)>,
    /// The bytes changed from `top` up and anywhere else, one entry an
    /// address, in address order: what is there at the start and what the
    /// walk stored last.
    above: Vec<(u32, u8, u8)>,
}

impl<'a> Walk<'a> {
    fn new(regs: &Regs, env: &'a Env<'a>) -> Self {
        Self {
            r: regs.gpr,
            eip: regs.eip,
            fl: regs.eflags,
            undef: 0,
            used_undef: Cell::new(false),
            fs_base: regs.fs_base,
            seg: 0,
            yields: false,
            handles: Vec::new(),
            releases: Vec::new(),
            alertable: false,
            insn: regs.eip,
            outside: Vec::new(),
            used: Cell::new(0),
            replaced: 0,
            env,
            top: regs.gpr[reg::ESP],
            read: RefCell::default(),
            below: Vec::new(),
            above: Vec::new(),
        }
    }

    /// The instruction that first changed a byte outside the stack's window
    /// that is not as it was at the start.
    fn changed_outside(&self) -> Option<u32> {
        self.outside.iter().find_map(|&(at, insn)| {
            let i = self.above.binary_search_by_key(&at, |e| e.0).ok()?;
            (self.above[i].1 != self.above[i].2).then_some(insn)
        })
    }

    /// A walk that did not come back (`miss`) with a store outside the
    /// stack's window not undone: that store is why, the first thing that
    /// was not for nothing.
    fn store_first(&self, miss: Miss) -> Miss {
        self.changed_outside().map_or(miss, |at| Miss { why: Why::Store, at })
    }

    /// Whether everything the code used of the state at the start is as it
    /// was then.
    fn is_as_at_the_start(&self, regs: &Regs) -> bool {
        let used = |bit: usize| self.used.get() & 1 << bit != 0;
        (0..8).all(|i| self.r[i] == regs.gpr[i] || (i != reg::ESP && !used(i)))
            && (!used(FLAGS_BIT) || ((self.fl ^ regs.eflags) | self.undef) & FLAGS == 0)
            && self.above.iter().all(|&(_, was, is)| was == is)
    }

    /// A register (or the flags) is used.
    fn note_use(&self, bit: usize) {
        self.used.set(self.used.get() | (1 << bit & !self.replaced));
    }

    /// Flags are read: they count as used and have to be defined.
    fn read_flags(&self, flags: u32) {
        self.note_use(FLAGS_BIT);
        if self.undef & flags != 0 {
            self.used_undef.set(true);
        }
    }

    /// All flags get new values, but for `undef`, which have none.
    fn new_flags(&mut self, fl: u32, undef: u32) {
        self.note_replace(FLAGS_BIT);
        self.fl = (self.fl & !FLAGS) | fl;
        self.undef = undef;
    }

    /// Some flags (`of`) get new values, but for `undef` (of them), which
    /// have none. The others stay.
    fn change_flags(&mut self, of: u32, fl: u32, undef: u32) {
        self.note_use(FLAGS_BIT);
        self.fl = (self.fl & !of) | fl;
        self.undef = (self.undef & !of) | undef;
    }

    /// A register (or the flags) gets a value that has nothing of its own.
    fn note_replace(&mut self, bit: usize) {
        self.replaced |= 1 << bit & !self.used.get();
    }

    fn rd(&self, i: usize) -> u32 {
        self.note_use(i);
        self.r[i]
    }

    fn wr(&mut self, i: usize, v: u32) {
        self.note_replace(i);
        self.r[i] = v;
    }

    /// A byte of RAM whose value the walk uses.
    fn ram(&self, a: u32) -> Result<u8, Why> {
        let mut b = [0u8];
        (self.env.read)(a, &mut b).then_some(()).ok_or(not_ram(a))?;
        self.read.borrow_mut().push((a, Some(b[0])));
        Ok(b[0])
    }

    /// What was read, each address once: with its value if the walk ever
    /// used it. `None` if one had two values: a device or another thread of
    /// the host wrote it meanwhile, and the walk saw some of both.
    fn take_read(&self) -> Option<Vec<(u32, Option<u8>)>> {
        let mut read = self.read.take();
        // a value comes before none
        read.sort_unstable_by_key(|&(at, b)| (at, std::cmp::Reverse(b)));
        read.dedup();
        let two = |w: &[(u32, Option<u8>)]| w[0].0 == w[1].0 && w[1].1.is_some();
        if read.windows(2).any(two) {
            return None;
        }
        read.dedup_by_key(|r| r.0);
        Some(read)
    }

    fn is_below(&self, a: u32) -> bool {
        a.wrapping_sub(self.top.wrapping_sub(STACK_ROOM)) < STACK_ROOM
    }

    fn is_above(&self, a: u32) -> bool {
        a.wrapping_sub(self.top) < STACK_ABOVE
    }

    fn fetch8(&mut self) -> Result<u8, Why> {
        if self.eip.wrapping_sub(self.env.trap.0) < self.env.trap.1.wrapping_sub(self.env.trap.0) {
            return Err(Why::Kernel(self.eip.wrapping_sub(self.env.trap.0)));
        }
        // Code is read from RAM, so it may not be what the walk stored.
        let changed = |at| self.above.binary_search_by_key(&at, |e| e.0).is_ok();
        if self.is_below(self.eip) || changed(self.eip) {
            return Err(Why::Stale);
        }
        let b = self.ram(self.eip)?;
        self.eip = self.eip.wrapping_add(1);
        Ok(b)
    }

    fn fetch32(&mut self) -> Result<u32, Why> {
        let mut v = 0u32;
        for i in 0..4 {
            v |= u32::from(self.fetch8()?) << (8 * i);
        }
        Ok(v)
    }

    fn fetch16(&mut self) -> Result<u32, Why> {
        Ok(u32::from(self.fetch8()?) | u32::from(self.fetch8()?) << 8)
    }

    /// An 8-bit displacement or immediate, sign-extended.
    fn fetch8s(&mut self) -> Result<u32, Why> {
        Ok(self.fetch8()? as i8 as u32)
    }

    fn load(&self, a: u32, bytes: u32) -> Result<u32, Why> {
        let mut v = 0u32;
        for i in 0..bytes {
            let at = a.wrapping_add(i);
            let b = if self.is_below(at) {
                let i = self.below.binary_search_by_key(&at, |e| e.0).map_err(|_| Why::Stale)?;
                self.below[i].1
            } else {
                let stored = self.above.binary_search_by_key(&at, |e| e.0);
                if let Ok(i) = stored { self.above[i].2 } else { self.ram(at)? }
            };
            v |= u32::from(b) << (8 * i);
        }
        Ok(v)
    }

    fn store(&mut self, a: u32, bytes: u32, v: u32) -> Result<(), Why> {
        for i in 0..bytes {
            let at = a.wrapping_add(i);
            let b = (v >> (8 * i)) as u8;
            let mut now = [0u8];
            (self.env.read)(at, &mut now).then_some(()).ok_or(not_ram(at))?; // RAM, not a device
            // What is below the pointer now makes no difference.
            let used = (!self.is_below(at)).then_some(now[0]);
            self.read.borrow_mut().push((at, used));
            if self.is_below(at) {
                match self.below.binary_search_by_key(&at, |e| e.0) {
                    Ok(i) => self.below[i].1 = b,
                    Err(i) => self.below.insert(i, (at, b)),
                }
            } else {
                match self.above.binary_search_by_key(&at, |e| e.0) {
                    Ok(i) => self.above[i].2 = b,
                    Err(_) if now[0] == b => {}
                    Err(i) => {
                        self.above.insert(i, (at, now[0], b));
                        if !self.is_above(at) {
                            self.outside.push((at, self.insn));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn reg8(&self, i: usize) -> u32 {
        if i < 4 { self.rd(i) & 0xFF } else { (self.rd(i - 4) >> 8) & 0xFF }
    }

    fn set_reg8(&mut self, i: usize, v: u32) {
        if i < 4 {
            // The rest of the register stays: it counts as used.
            self.wr(i, (self.rd(i) & !0xFF) | (v & 0xFF));
        } else {
            self.wr(i - 4, (self.rd(i - 4) & !0xFF00) | ((v & 0xFF) << 8));
        }
    }

    /// The ModRM byte and what follows it: the `reg` field and the operand.
    fn modrm(&mut self) -> Result<(usize, Rm), Why> {
        let m = self.fetch8()?;
        let (mode, regf, rm) = (m >> 6, usize::from((m >> 3) & 7), usize::from(m & 7));
        if mode == 3 {
            return Ok((regf, Rm::Reg(rm)));
        }
        let mut addr = 0u32;
        let mut base = Some(rm);
        if rm == 4 {
            let sib = self.fetch8()?;
            let (scale, index, b) = (sib >> 6, usize::from((sib >> 3) & 7), usize::from(sib & 7));
            if index != 4 {
                addr = self.rd(index) << scale;
            }
            base = Some(b);
        }
        if mode == 0 && base == Some(5) {
            base = None;
            addr = addr.wrapping_add(self.fetch32()?);
        }
        if let Some(b) = base {
            addr = addr.wrapping_add(self.rd(b));
        }
        match mode {
            1 => addr = addr.wrapping_add(self.fetch8s()?),
            2 => addr = addr.wrapping_add(self.fetch32()?),
            _ => {}
        }
        Ok((regf, Rm::Mem(addr.wrapping_add(self.seg))))
    }

    fn get(&self, rm: Rm, bits: u32) -> Result<u32, Why> {
        match rm {
            Rm::Reg(i) => Ok(self.get_reg(i, bits)),
            Rm::Mem(a) => self.load(a, bits / 8),
        }
    }

    fn set(&mut self, rm: Rm, bits: u32, v: u32) -> Result<(), Why> {
        match rm {
            Rm::Reg(i) => self.set_reg(i, bits, v),
            Rm::Mem(a) => self.store(a, bits / 8, v)?,
        }
        Ok(())
    }

    fn get_reg(&self, i: usize, bits: u32) -> u32 {
        match bits {
            8 => self.reg8(i),
            16 => self.rd(i) & 0xFFFF,
            _ => self.rd(i),
        }
    }

    fn set_reg(&mut self, i: usize, bits: u32, v: u32) {
        match bits {
            8 => self.set_reg8(i, v),
            // The upper half stays: it counts as used.
            16 => self.wr(i, (self.rd(i) & !0xFFFF) | (v & 0xFFFF)),
            _ => self.wr(i, v),
        }
    }

    fn imm(&mut self, bits: u32) -> Result<u32, Why> {
        match bits {
            8 => Ok(u32::from(self.fetch8()?)),
            16 => self.fetch16(),
            _ => self.fetch32(),
        }
    }

    fn push(&mut self, v: u32) -> Result<(), Why> {
        self.r[reg::ESP] = self.r[reg::ESP].wrapping_sub(4);
        self.store(self.r[reg::ESP], 4, v)
    }

    fn pop(&mut self) -> Result<u32, Why> {
        let v = self.load(self.r[reg::ESP], 4)?;
        self.r[reg::ESP] = self.r[reg::ESP].wrapping_add(4);
        Ok(v)
    }

    /// The eight operations of the 00h to 3Fh block and of group 1 (ADD, OR,
    /// ADC, SBB, AND, SUB, XOR, CMP): sets the flags, returns the result
    /// (which CMP's caller drops).
    fn alu(&mut self, kind: usize, a: u32, b: u32, bits: u32) -> u32 {
        let mask = (1u64 << bits) - 1;
        let sign = 1u64 << (bits - 1);
        let (a, b) = (u64::from(a) & mask, u64::from(b) & mask);
        let c = u64::from(self.fl & CF != 0);
        if matches!(kind, 2 | 3) {
            self.read_flags(CF); // ADC and SBB add the carry
        }
        let (res, cf, of) = match kind {
            0 | 2 => {
                let s = a + b + if kind == 2 { c } else { 0 };
                (s & mask, s > mask, (a ^ s) & (b ^ s) & sign != 0)
            }
            3 | 5 | 7 => {
                let sub = b + if kind == 3 { c } else { 0 };
                let d = a.wrapping_sub(sub) & mask;
                (d, a < sub, (a ^ b) & (a ^ d) & sign != 0)
            }
            1 => (a | b, false, false),
            4 => (a & b, false, false),
            _ => (a ^ b, false, false),
        };
        let fl = flag(CF, cf) | flag(OF, of) | result_flags(res, sign);
        self.new_flags(fl, 0);
        res as u32
    }

    /// INC and DEC: they leave CF as it was before.
    fn inc_dec(&mut self, down: bool, v: u32, bits: u32) -> u32 {
        let (cf, undef) = (self.fl & CF, self.undef & CF);
        self.note_use(FLAGS_BIT);
        let v = self.alu(if down { 5 } else { 0 }, v, 1, bits);
        self.fl = (self.fl & !CF) | cf;
        self.undef |= undef;
        v
    }

    /// The shifts and rotates of group 2 (ROL, ROR, RCL, RCR, SHL, SHR, SAL,
    /// SAR). `None` for a count as large as the operand, which no title
    /// needs and where the flags differ between processors, and for RCL and
    /// RCR by more than 1.
    fn shift(&mut self, kind: usize, v: u32, count: u32, bits: u32) -> Option<u32> {
        let count = count & 31;
        if count == 0 {
            return Some(v); // nothing changes, the flags included
        }
        if count >= bits || (matches!(kind, 2 | 3) && count != 1) {
            return None;
        }
        let mask = ((1u64 << bits) - 1) as u32;
        let bit = |v: u32, n: u32| v >> n & 1 != 0;
        let top = bits - 1;
        let (res, cf, of) = match kind {
            0 => {
                let r = (v << count | v >> (bits - count)) & mask;
                (r, bit(r, 0), bit(r, top) != bit(r, 0))
            }
            1 => {
                let r = (v >> count | v << (bits - count)) & mask;
                (r, bit(r, top), bit(r, top) != bit(r, top - 1))
            }
            2 => {
                self.read_flags(CF);
                let r = (v << 1 | self.fl & CF) & mask;
                (r, bit(v, top), bit(r, top) != bit(v, top))
            }
            3 => {
                self.read_flags(CF);
                let r = v >> 1 | (self.fl & CF) << top;
                (r, bit(v, 0), bit(r, top) != bit(r, top - 1))
            }
            4 | 6 => {
                let (r, cf) = ((v << count) & mask, bit(v, bits - count));
                (r, cf, bit(r, top) != cf)
            }
            5 => (v >> count, bit(v, count - 1), bit(v, top)),
            _ => {
                let signed = ((v << (32 - bits)) as i32) >> (32 - bits);
                ((signed >> count) as u32 & mask, bit(v, count - 1), false)
            }
        };
        // OF is defined for a count of 1 alone.
        let undef = if count == 1 { 0 } else { OF };
        let fl = flag(CF, cf) | flag(OF, of);
        if kind < 4 {
            self.change_flags(CF | OF, fl, undef);
        } else {
            self.new_flags(fl | result_flags(u64::from(res), 1 << top), undef);
        }
        Some(res)
    }

    /// SHLD and SHRD of 32-bit operands.
    fn double_shift(&mut self, right: bool, v: u32, from: u32, count: u32) -> u32 {
        let count = count & 31;
        if count == 0 {
            return v;
        }
        let (res, cf) = if right {
            (v >> count | from << (32 - count), v >> (count - 1) & 1 != 0)
        } else {
            (v << count | from >> (32 - count), v >> (32 - count) & 1 != 0)
        };
        let of = (v ^ res) >> 31 != 0;
        let fl = flag(CF, cf) | flag(OF, of) | result_flags(u64::from(res), 1 << 31);
        self.new_flags(fl, if count == 1 { 0 } else { OF });
        res
    }

    /// The flags of a multiplication: CF and OF say that the result needs
    /// more than its low half, and the others are undefined.
    fn mul_flags(&mut self, more: bool) {
        self.new_flags(flag(CF, more) | flag(OF, more), SF | ZF | PF);
    }

    /// IMUL into one register.
    fn imul(&mut self, a: u32, b: u32) -> u32 {
        let full = i64::from(a as i32) * i64::from(b as i32);
        self.mul_flags(full != i64::from(full as i32));
        full as u32
    }

    /// MUL, IMUL, DIV and IDIV of group 3 (4 to 7) on EDX:EAX. `None` for a
    /// division that raises an exception.
    fn mul_div(&mut self, kind: usize, v: u32) -> Option<()> {
        let eax = self.rd(reg::EAX);
        let (low, high) = match kind {
            4 => {
                let full = u64::from(eax) * u64::from(v);
                self.mul_flags(full >> 32 != 0);
                (full as u32, (full >> 32) as u32)
            }
            5 => {
                let full = i64::from(eax as i32) * i64::from(v as i32);
                self.mul_flags(full != i64::from(full as i32));
                (full as u32, (full >> 32) as u32)
            }
            _ => {
                let n = u64::from(self.rd(reg::EDX)) << 32 | u64::from(eax);
                let (q, r) = if kind == 6 {
                    let d = u64::from(v);
                    (u32::try_from(n.checked_div(d)?).ok()?, (n % d) as u32)
                } else {
                    let (n, d) = (n as i64, i64::from(v as i32));
                    let q = i32::try_from(n.checked_div(d)?).ok()?;
                    (q as u32, n.wrapping_rem(d) as u32)
                };
                self.new_flags(0, FLAGS);
                (q, r)
            }
        };
        self.wr(reg::EAX, low);
        self.wr(reg::EDX, high);
        Some(())
    }

    /// A condition code (the low four bits of Jcc and SETcc).
    fn cond(&self, cc: u8) -> bool {
        self.read_flags(match cc >> 1 {
            0 => OF,
            1 => CF,
            2 => ZF,
            3 => CF | ZF,
            4 => SF,
            5 => PF,
            6 => SF | OF,
            _ => ZF | SF | OF,
        });
        let f = |b| self.fl & b != 0;
        let v = match cc >> 1 {
            0 => f(OF),
            1 => f(CF),
            2 => f(ZF),
            3 => f(CF) || f(ZF),
            4 => f(SF),
            5 => f(PF),
            6 => f(SF) != f(OF),
            _ => f(ZF) || f(SF) != f(OF),
        };
        v != (cc & 1 != 0)
    }

    fn jump(&mut self, rel: u32) {
        self.eip = self.eip.wrapping_add(rel);
    }

    /// One instruction; an error for one this interpreter does not know, a
    /// store it does not allow, memory that is not RAM or a flag that is not
    /// defined.
    fn step(&mut self) -> Result<(), Why> {
        self.seg = 0;
        let ordinal = self.eip.wrapping_sub(self.env.trap.0);
        if ordinal == NT_YIELD_EXECUTION && self.env.alone {
            // As the kernel returns from it (a stdcall without arguments):
            // EDX:EAX the result, the return address popped.
            self.eip = self.pop()?;
            self.wr(reg::EAX, STATUS_NO_YIELD_PERFORMED);
            self.wr(reg::EDX, 0);
            self.yields = true;
            return Ok(());
        }
        let in_trap =
            self.eip.wrapping_sub(self.env.trap.0) < self.env.trap.1.wrapping_sub(self.env.trap.0);
        if in_trap && let Some(status) = self.export(ordinal)? {
            // A stdcall: EDX:EAX the status, the return address and the
            // arguments popped.
            let ret = self.pop()?;
            let args = match ordinal {
                NT_RELEASE_MUTANT => 8,
                NT_WAIT_FOR_SINGLE_OBJECT => 12,
                _ => 16,
            };
            self.r[reg::ESP] = self.r[reg::ESP].wrapping_add(args);
            self.eip = ret;
            self.wr(reg::EAX, status);
            self.wr(reg::EDX, 0);
            return Ok(());
        }
        self.instruction()?;
        if self.used_undef.get() { Err(Why::Undefined) } else { Ok(()) }
    }

    /// An export at the top of the stack's call, as the kernel would do it,
    /// if the walk can say exactly what that is: its status. `None` for one
    /// it does not take, and an error for one it takes that would not be
    /// for nothing here.
    fn export(&mut self, ordinal: u32) -> Result<Option<u32>, Why> {
        let esp = self.r[reg::ESP];
        let arg = |w: &Self, i: u32| w.load(esp.wrapping_add(4 + 4 * i), 4);
        let no = Why::Kernel(ordinal);
        match ordinal {
            NT_WAIT_FOR_SINGLE_OBJECT | NT_WAIT_FOR_SINGLE_OBJECT_EX => {
                let handle = arg(self, 0)?;
                // NtWaitForSingleObject(Handle, Alertable, Timeout);
                // ...Ex(Handle, WaitMode, Alertable, Timeout).
                let alertable =
                    arg(self, if ordinal == NT_WAIT_FOR_SINGLE_OBJECT { 1 } else { 2 })?;
                let obj = self.object(handle).ok_or(no)?;
                if alertable & 0xFF != 0 {
                    if self.env.kernel.apc_pending() {
                        return Err(no);
                    }
                    self.alertable = true;
                }
                if self.load(obj, 1)? != u32::from(OBJ_MUTANT) {
                    return Err(no);
                }
                let state = self.load(obj + HDR_SIGNAL_STATE, 4)? as i32;
                let owner = self.load(obj + MUTANT_OWNER, 4)?;
                let me = self.env.kernel.ethread();
                if state <= 0 && owner != me {
                    return Err(no); // the thread would wait
                }
                // Taken, as `ke.rs`'s `acquire` does.
                self.store(obj + HDR_SIGNAL_STATE, 4, state.wrapping_sub(1) as u32)?;
                self.store(obj + MUTANT_OWNER, 4, me)?;
                Ok(Some(0))
            }
            NT_RELEASE_MUTANT => {
                let (handle, previous) = (arg(self, 0)?, arg(self, 1)?);
                let obj = self.object(handle).ok_or(no)?;
                if self.load(obj, 1)? != u32::from(OBJ_MUTANT) {
                    return Err(no);
                }
                let old = self.load(obj + HDR_SIGNAL_STATE, 4)? as i32;
                // As `ke.rs`'s `release_mutant`: a free mutant would be
                // signalled, which may wake a waiter or let a thread of higher
                // priority run.
                let new = old.wrapping_add(1);
                self.store(obj + HDR_SIGNAL_STATE, 4, new as u32)?;
                if new > 0 {
                    if self.env.kernel.waited(obj) || self.env.kernel.outranked() {
                        return Err(no);
                    }
                    self.store(obj + MUTANT_OWNER, 4, 0)?;
                    if !self.releases.contains(&obj) {
                        self.releases.push(obj);
                    }
                }
                if previous != 0 {
                    self.store(previous, 4, old as u32)?;
                }
                Ok(Some(0))
            }
            _ => Ok(None),
        }
    }

    /// The object behind a handle, noted for the proof.
    fn object(&mut self, handle: u32) -> Option<u32> {
        let obj = self.env.kernel.object(handle);
        if obj == 0 {
            return None;
        }
        if !self.handles.contains(&(handle, obj)) {
            self.handles.push((handle, obj));
        }
        Some(obj)
    }

    fn instruction(&mut self) -> Result<(), Why> {
        let mut op = self.fetch8()?;
        if op == 0xF0 {
            // LOCK: one processor, nothing to lock against.
            op = self.fetch8()?;
        }
        // The prefixes: FS, and 16-bit operands for the instructions in
        // `has_16_bit_form`. Each at most once, in either order.
        let mut word = 32;
        for _ in 0..2 {
            match op {
                0x64 if self.seg == 0 => self.seg = self.fs_base,
                0x66 if word == 32 => word = 16,
                _ => break,
            }
            op = self.fetch8()?;
        }
        let unknown = |group: usize| Why::Unknown(u32::from(op), group as u8);
        if word == 16 && !has_16_bit_form(op) {
            return Err(Why::Unknown(0x6600 | u32::from(op), 0));
        }
        // byte forms have bit 0 clear in every block used here
        let bits = if op & 1 == 0 { 8 } else { word };
        match op {
            0x00..=0x3F if op & 7 < 6 => {
                let kind = usize::from(op >> 3);
                match op & 7 {
                    0 | 1 => {
                        let (regf, rm) = self.modrm()?;
                        let v = self.alu(kind, self.get(rm, bits)?, self.get_reg(regf, bits), bits);
                        if kind != 7 {
                            self.set(rm, bits, v)?;
                        }
                    }
                    2 | 3 => {
                        let (regf, rm) = self.modrm()?;
                        let v = self.alu(kind, self.get_reg(regf, bits), self.get(rm, bits)?, bits);
                        if kind != 7 {
                            self.set_reg(regf, bits, v);
                        }
                    }
                    _ => {
                        let b = self.imm(bits)?;
                        let v = self.alu(kind, self.get_reg(reg::EAX, bits), b, bits);
                        if kind != 7 {
                            self.set_reg(reg::EAX, bits, v);
                        }
                    }
                }
            }
            0x40..=0x4F => {
                let i = usize::from(op & 7);
                let v = self.inc_dec(op >= 0x48, self.get_reg(i, word), word);
                self.set_reg(i, word, v);
            }
            0x50..=0x57 => self.push(self.rd(usize::from(op & 7)))?,
            0x58..=0x5F => {
                let v = self.pop()?;
                self.wr(usize::from(op & 7), v);
            }
            0x68 => {
                let v = self.fetch32()?;
                self.push(v)?;
            }
            0x6A => {
                let v = self.fetch8s()?;
                self.push(v)?;
            }
            0x69 | 0x6B => {
                let (regf, rm) = self.modrm()?;
                let a = self.get(rm, 32)?;
                let b = if op == 0x6B { self.fetch8s()? } else { self.fetch32()? };
                let v = self.imul(a, b);
                self.wr(regf, v);
            }
            0x70..=0x7F => {
                let rel = self.fetch8s()?;
                if self.cond(op & 15) {
                    self.jump(rel);
                }
            }
            0x80 | 0x81 | 0x83 => {
                let (kind, rm) = self.modrm()?;
                let b = if op == 0x83 { self.fetch8s()? } else { self.imm(bits)? };
                let v = self.alu(kind, self.get(rm, bits)?, b, bits);
                if kind != 7 {
                    self.set(rm, bits, v)?;
                }
            }
            0x84 | 0x85 => {
                let (regf, rm) = self.modrm()?;
                self.alu(4, self.get(rm, bits)?, self.get_reg(regf, bits), bits);
            }
            0x86 | 0x87 => {
                let (regf, rm) = self.modrm()?;
                let (a, b) = (self.get(rm, bits)?, self.get_reg(regf, bits));
                self.set(rm, bits, b)?;
                self.set_reg(regf, bits, a);
            }
            0x88 | 0x89 => {
                let (regf, rm) = self.modrm()?;
                self.set(rm, bits, self.get_reg(regf, bits))?;
            }
            0x8A | 0x8B => {
                let (regf, rm) = self.modrm()?;
                let v = self.get(rm, bits)?;
                self.set_reg(regf, bits, v);
            }
            0x8D => {
                let (regf, rm) = self.modrm()?;
                let Rm::Mem(a) = rm else { return Err(unknown(0)) };
                if self.seg != 0 {
                    return Err(unknown(0)); // its address has no segment
                }
                self.wr(regf, a);
            }
            0x90 => {}
            0x91..=0x97 => {
                let i = usize::from(op & 7);
                let (a, b) = (self.rd(reg::EAX), self.rd(i));
                self.wr(reg::EAX, b);
                self.wr(i, a);
            }
            0x98 => {
                let v = self.rd(reg::EAX) as i16 as u32;
                self.wr(reg::EAX, v);
            }
            0x99 => {
                let v = ((self.rd(reg::EAX) as i32) >> 31) as u32;
                self.wr(reg::EDX, v);
            }
            0xF3 => (self.fetch8()? == 0x90).then_some(()).ok_or(unknown(0))?, // PAUSE
            0xA0 | 0xA1 => {
                let a = self.fetch32()?.wrapping_add(self.seg);
                let v = self.load(a, bits / 8)?;
                self.set_reg(reg::EAX, bits, v);
            }
            0xA2 | 0xA3 => {
                let a = self.fetch32()?.wrapping_add(self.seg);
                self.store(a, bits / 8, self.get_reg(reg::EAX, bits))?;
            }
            0xA8 | 0xA9 => {
                let b = self.imm(bits)?;
                self.alu(4, self.get_reg(reg::EAX, bits), b, bits);
            }
            0xB0..=0xB7 => {
                let v = self.imm(8)?;
                self.set_reg8(usize::from(op & 7), v);
            }
            0xB8..=0xBF => {
                let v = self.imm(word)?;
                self.set_reg(usize::from(op & 7), word, v);
            }
            0xC0 | 0xC1 | 0xD0..=0xD3 => {
                let (kind, rm) = self.modrm()?;
                let v = self.get(rm, bits)?;
                let count = match op {
                    0xC0 | 0xC1 => u32::from(self.fetch8()?),
                    0xD0 | 0xD1 => 1,
                    _ => self.rd(reg::ECX) & 0xFF,
                };
                let v = self.shift(kind, v, count, bits).ok_or(unknown(kind))?;
                self.set(rm, bits, v)?;
            }
            0xC2 | 0xC3 => {
                let extra = if op == 0xC2 {
                    u32::from(self.fetch8()?) | u32::from(self.fetch8()?) << 8
                } else {
                    0
                };
                self.eip = self.pop()?;
                self.r[reg::ESP] = self.r[reg::ESP].wrapping_add(extra);
            }
            0xC6 | 0xC7 => {
                let (regf, rm) = self.modrm()?;
                (regf == 0).then_some(()).ok_or(unknown(regf))?;
                let v = self.imm(bits)?;
                self.set(rm, bits, v)?;
            }
            0xC9 => {
                self.r[reg::ESP] = self.rd(reg::EBP);
                let v = self.pop()?;
                self.wr(reg::EBP, v);
            }
            0xE8 => {
                let rel = self.fetch32()?;
                self.push(self.eip)?;
                self.jump(rel);
            }
            0xE9 => {
                let rel = self.fetch32()?;
                self.jump(rel);
            }
            0xEB => {
                let rel = self.fetch8s()?;
                self.jump(rel);
            }
            0xF6 | 0xF7 => {
                let (regf, rm) = self.modrm()?;
                match regf {
                    0 => {
                        let b = self.imm(bits)?; // TEST
                        self.alu(4, self.get(rm, bits)?, b, bits);
                    }
                    2 => {
                        let v = !self.get(rm, bits)?;
                        self.set(rm, bits, v)?;
                    }
                    3 => {
                        let v = self.alu(5, 0, self.get(rm, bits)?, bits);
                        self.set(rm, bits, v)?;
                    }
                    4..=7 if bits == 32 => {
                        let v = self.get(rm, bits)?;
                        self.mul_div(regf, v).ok_or(unknown(regf))?;
                    }
                    _ => return Err(unknown(regf)),
                }
            }
            0xF5 => {
                self.read_flags(CF);
                self.change_flags(CF, (self.fl ^ CF) & CF, 0);
            }
            0xF8 | 0xF9 => self.change_flags(CF, flag(CF, op == 0xF9), 0),
            0xFE | 0xFF => {
                let (regf, rm) = self.modrm()?;
                let v = self.get(rm, bits)?;
                match regf {
                    0 | 1 => {
                        let v = self.inc_dec(regf == 1, v, bits);
                        self.set(rm, bits, v)?;
                    }
                    _ if bits != 32 => return Err(unknown(regf)),
                    2 => {
                        self.push(self.eip)?;
                        self.eip = v;
                    }
                    4 => self.eip = v,
                    6 => self.push(v)?,
                    _ => return Err(unknown(regf)),
                }
            }
            0x0F => {
                let op2 = self.fetch8()?;
                match op2 {
                    0x31 => return Err(Why::Clock),
                    0x40..=0x4F => {
                        let (regf, rm) = self.modrm()?;
                        let v = self.get(rm, 32)?;
                        if self.cond(op2 & 15) {
                            self.wr(regf, v);
                        }
                    }
                    0xA3 | 0xBA => {
                        // BT: the bit alone; BTS, BTR and BTC are not known,
                        // nor is a bit number that moves a memory operand.
                        let (regf, rm) = self.modrm()?;
                        let known = if op2 == 0xBA { regf == 4 } else { matches!(rm, Rm::Reg(_)) };
                        known
                            .then_some(())
                            .ok_or(Why::Unknown(0x0F00 | u32::from(op2), regf as u8))?;
                        let v = self.get(rm, 32)?;
                        let n = if op2 == 0xBA { u32::from(self.fetch8()?) } else { self.rd(regf) };
                        let set = flag(CF, v >> (n & 31) & 1 != 0);
                        self.change_flags(CF | OF | SF | PF, set, OF | SF | PF);
                    }
                    0xA4 | 0xA5 | 0xAC | 0xAD => {
                        let (regf, rm) = self.modrm()?;
                        let (v, from) = (self.get(rm, 32)?, self.rd(regf));
                        let count = if op2 & 1 == 0 {
                            u32::from(self.fetch8()?)
                        } else {
                            self.rd(reg::ECX)
                        };
                        let v = self.double_shift(op2 >= 0xAC, v, from, count);
                        self.set(rm, 32, v)?;
                    }
                    0xAF => {
                        let (regf, rm) = self.modrm()?;
                        let v = self.imul(self.rd(regf), self.get(rm, 32)?);
                        self.wr(regf, v);
                    }
                    0xC1 => {
                        // XADD r/m32, r32: the sum to r/m, its old value to r.
                        let (regf, rm) = self.modrm()?;
                        let (old, add) = (self.get(rm, 32)?, self.rd(regf));
                        let sum = self.alu(0, old, add, 32);
                        self.set(rm, 32, sum)?;
                        self.wr(regf, old);
                    }
                    0xB1 => {
                        // CMPXCHG r/m32, r32: compared with EAX; equal, r to
                        // r/m; not, r/m to EAX (and r/m stored back, as the
                        // processor does).
                        let (regf, rm) = self.modrm()?;
                        let v = self.get(rm, 32)?;
                        let eax = self.rd(reg::EAX);
                        self.alu(7, eax, v, 32);
                        if eax == v {
                            let new = self.rd(regf);
                            self.set(rm, 32, new)?;
                        } else {
                            self.set(rm, 32, v)?;
                            self.wr(reg::EAX, v);
                        }
                    }
                    0xC8..=0xCF => {
                        let i = usize::from(op2 & 7);
                        let v = self.rd(i).swap_bytes();
                        self.wr(i, v);
                    }
                    0x80..=0x8F => {
                        let rel = self.fetch32()?;
                        if self.cond(op2 & 15) {
                            self.jump(rel);
                        }
                    }
                    0x90..=0x9F => {
                        let (_, rm) = self.modrm()?;
                        self.set(rm, 8, u32::from(self.cond(op2 & 15)))?;
                    }
                    0xB6 | 0xB7 | 0xBE | 0xBF => {
                        let from = if op2 & 1 == 0 { 8 } else { 16 };
                        let (regf, rm) = self.modrm()?;
                        let v = match rm {
                            Rm::Reg(i) if from == 8 => self.reg8(i),
                            Rm::Reg(i) => self.rd(i) & 0xFFFF,
                            Rm::Mem(a) => self.load(a, from / 8)?,
                        };
                        let v = match (op2, from) {
                            (0xBE, _) => v as u8 as i8 as u32,
                            (0xBF, _) => v as u16 as i16 as u32,
                            _ => v,
                        };
                        self.wr(regf, v);
                    }
                    _ => return Err(Why::Unknown(0x0F00 | u32::from(op2), 0)),
                }
            }
            _ => return Err(unknown(0)),
        }
        Ok(())
    }
}

/// One step of the walk from `regs`: the registers after it.
#[cfg(test)]
pub(crate) fn step_once(regs: &Regs, env: &Env) -> Result<Regs, Why> {
    step_once_stored(regs, env).map(|(r, _)| r)
}

/// [`step_once`], with the bytes the step stored outside the stack's top:
/// address and value.
#[cfg(test)]
pub(crate) fn step_once_stored(regs: &Regs, env: &Env) -> Result<(Regs, Vec<(u32, u8)>), Why> {
    let mut w = Walk::new(regs, env);
    w.step()?;
    let stored = w.above.iter().map(|&(at, _, is)| (at, is)).collect();
    Ok((Regs { gpr: w.r, eip: w.eip, eflags: w.fl, fs_base: regs.fs_base }, stored))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// RAM from 0x1000 on with `code` at 0x1_0000, a stack under 0x8000 and
    /// nothing mapped at 0xFD00_0000 (a device).
    struct Mem(RefCell<Vec<u8>>);

    const CODE: u32 = 0x1_0000;
    const DATA: u32 = 0x2_0000;

    impl Mem {
        fn new(code: &[u8]) -> Self {
            let mut m = vec![0u8; 0x4_0000];
            m[CODE as usize..CODE as usize + code.len()].copy_from_slice(code);
            Self(RefCell::new(m))
        }

        fn w32(&self, a: u32, v: u32) {
            self.0.borrow_mut()[a as usize..a as usize + 4].copy_from_slice(&v.to_le_bytes());
        }

        fn walk(&self, regs: &Regs) -> Result<(), Miss> {
            self.with_env(|env| prove_wait_loop(regs, env)).map(|_| ())
        }

        fn with_env<T>(&self, f: impl FnOnce(&Env) -> T) -> T {
            let read = |a: u32, buf: &mut [u8]| {
                let m = self.0.borrow();
                let (a, n) = (a as usize, buf.len());
                if a < 0x1000 || a + n > m.len() {
                    return false;
                }
                buf.copy_from_slice(&m[a..a + n]);
                true
            };
            f(&Env { read: &read, trap: (0x3_0000, 0x3_1000), alone: true, kernel: &NoObjects })
        }

        fn proves(&self, regs: &Regs) -> bool {
            self.walk(regs).is_ok()
        }
    }

    fn regs_at(eip: u32) -> Regs {
        let mut r = Regs { eip, eflags: 0x202, ..Regs::default() };
        r.gpr[reg::ESP] = 0x8000;
        r
    }

    /// Halo's wait for a vertical blank, as its main thread runs it at the
    /// menu: a 64-bit count at DATA against the target in ESI:EDI.
    fn halo_loop() -> Vec<u8> {
        let mut c = vec![0xA1];
        c.extend(DATA.to_le_bytes()); // top: mov eax, [count]
        c.extend([0x39, 0x35]);
        c.extend((DATA + 4).to_le_bytes()); // cmp [count+4], esi
        c.extend([0x7C, 0xF3]); // jl top
        c.extend([0x7F, 0x04]); // jg out
        c.extend([0x3B, 0xC7]); // cmp eax, edi
        c.extend([0x72, 0xED]); // jb top
        c.push(0xC3); // out: ret
        c
    }

    #[test]
    fn a_loop_that_only_compares_memory_is_proven_from_each_of_its_instructions() {
        let m = Mem::new(&halo_loop());
        m.w32(DATA, 5);
        for at in [0u32, 5, 11, 13, 15, 17] {
            let mut r = regs_at(CODE + at);
            r.gpr[reg::EDI] = 9; // the count has not reached the target
            if at >= 5 {
                r.gpr[reg::EAX] = 5; // loaded already
            }
            if at >= 11 {
                r.eflags |= ZF | PF; // the high halves compared equal
            }
            if at >= 17 {
                r.eflags = 0x202 | CF | SF | PF; // 5 below 9
            }
            assert!(m.proves(&r), "from +{at}");
        }
    }

    #[test]
    fn the_same_loop_is_not_proven_once_the_count_reaches_its_target() {
        let m = Mem::new(&halo_loop());
        let mut r = regs_at(CODE);
        r.gpr[reg::EDI] = 9;
        m.w32(DATA, 8);
        assert!(m.proves(&r));
        m.w32(DATA, 9);
        assert!(!m.proves(&r), "the loop leaves: it must run");
    }

    #[test]
    fn a_loop_that_counts_in_memory_or_in_a_register_is_not_proven() {
        // inc dword [DATA]; jmp -8
        let mut c = vec![0xFF, 0x05];
        c.extend(DATA.to_le_bytes());
        c.extend([0xEB, 0xF8]);
        assert!(!Mem::new(&c).proves(&regs_at(CODE)), "INC of memory is not known at all");
        // add dword [DATA], 1; jmp -9
        let mut c = vec![0x83, 0x05];
        c.extend(DATA.to_le_bytes());
        c.extend([0x01, 0xEB, 0xF7]);
        assert!(!Mem::new(&c).proves(&regs_at(CODE)), "a store that changes memory");
        // inc ecx; jmp -3
        assert!(!Mem::new(&[0x41, 0xEB, 0xFD]).proves(&regs_at(CODE)), "a register that moves");
    }

    /// X2: Wolverine's Revenge shows its legal screen for 300 vertical
    /// blanks: a count in ESI around a function that waits for the next one.
    #[test]
    fn a_wait_that_is_over_is_not_proven_by_the_next_wait() {
        // top:  call wait; dec esi; jnz top; ret
        // wait: mov eax, [DATA]
        // spin: cmp eax, [DATA]; je spin; ret
        let mut c = vec![0xE8, 0x04, 0, 0, 0, 0x4E, 0x75, 0xF8, 0xC3, 0xA1];
        c.extend(DATA.to_le_bytes());
        c.extend([0x3B, 0x05]);
        c.extend(DATA.to_le_bytes());
        c.extend([0x74, 0xF8, 0xC3]);
        let m = Mem::new(&c);
        m.w32(DATA, 7);
        m.w32(0x8000, CODE + 5); // wait's return address
        for (at, flags) in [(14, 0x202), (20, 0x202 | ZF | PF)] {
            let mut r = Regs { eflags: flags, ..regs_at(CODE + at) };
            r.gpr[reg::ESI] = 300;
            r.gpr[reg::EAX] = 7;
            assert!(m.proves(&r), "from +{at}: no blank has come");
            // It came: the thread counts it and waits for another. Held
            // here, where the next wait is only ahead, it would never count.
            r.gpr[reg::EAX] = 6;
            assert!(!m.proves(&r), "from +{at}: the wait is over");
        }
    }

    #[test]
    fn a_loop_that_calls_a_function_to_read_its_flag_is_proven() {
        // top: push 1; call f; add esp, 4; test eax, eax; jz top; ret
        // f:   push ebp; mov ebp, esp; mov eax, [DATA]; pop ebp; ret
        let mut c =
            vec![0x6A, 0x01, 0xE8, 0x08, 0, 0, 0, 0x83, 0xC4, 0x04, 0x85, 0xC0, 0x74, 0xF2, 0xC3];
        c.extend([0x55, 0x8B, 0xEC, 0xA1]);
        c.extend(DATA.to_le_bytes());
        c.extend([0x5D, 0xC3]);
        let m = Mem::new(&c);
        assert!(m.proves(&regs_at(CODE)), "from the caller");
        // stopped inside f, after its prologue: the caller's pushes are
        // above the stack pointer now and must store what is there
        let mut r = regs_at(CODE + 18);
        r.gpr[reg::ESP] = 0x8000 - 12;
        r.gpr[reg::EBP] = 0x8000 - 12;
        m.w32(0x8000 - 12, 0); // saved ebp
        m.w32(0x8000 - 8, CODE + 7); // return address
        m.w32(0x8000 - 4, 1); // the argument
        assert!(m.proves(&r), "from the function");
        m.w32(DATA, 1);
        assert!(!m.proves(&r), "the flag is set: the loop leaves");
    }

    #[test]
    fn straight_code_that_calls_one_function_twice_is_not_proven() {
        // Tiger Woods at 000b0486: call f; ...; call f; call f; and on. At
        // f's first instruction the second and third time the registers are
        // the same and only the return address on the stack differs.
        //   call f; call f; call f; rdtsc (the walk gives up there)
        //   f: mov eax, 0x22fff0; ret
        let mut c = vec![0xE8, 0x0C, 0, 0, 0, 0xE8, 0x07, 0, 0, 0, 0xE8, 0x02, 0, 0, 0, 0x0F, 0x31];
        c.extend([0xB8, 0xF0, 0xFF, 0x22, 0x00, 0xC3]);
        assert!(!Mem::new(&c).proves(&regs_at(CODE)));
        // the same calls in a loop are a wait loop: the stack repeats too
        //   top: call f; call f; jmp top
        let mut c = vec![0xE8, 0x07, 0, 0, 0, 0xE8, 0x02, 0, 0, 0, 0xEB, 0xF4];
        c.extend([0xB8, 0xF0, 0xFF, 0x22, 0x00, 0xC3]);
        assert!(Mem::new(&c).proves(&regs_at(CODE)));
    }

    /// Direct3D's wait for a vertical blank, as Dead or Alive 3 has it: a
    /// delay (a variable on the stack counted down) and a look at two counts
    /// in memory, which are at DATA and DATA+4 here. The delay is at +0x20.
    fn d3d_wait(delay: u32) -> Vec<u8> {
        let mut c = vec![0xE8, 0x1B, 0, 0, 0, 0x8B, 0x15]; // top: call delay
        c.extend(DATA.to_le_bytes()); // mov edx, [shown]
        c.push(0xA1);
        c.extend((DATA + 4).to_le_bytes()); // mov eax, [queued]
        c.extend([0x2B, 0xC2, 0x83, 0xF8, 0x02, 0x73, 0xE9, 0xF4]); // sub eax, edx; cmp eax, 2; jae top; hlt
        c.resize(0x20, 0x90);
        c.extend([0x51, 0xC7, 0x04, 0x24]);
        c.extend(delay.to_le_bytes()); // push ecx; mov dword [esp], delay
        c.extend([0x8B, 0x04, 0x24, 0x48, 0x89, 0x04, 0x24, 0x75, 0xF7, 0x59, 0xC3]); // again: mov eax, [esp]; dec eax; mov [esp], eax; jne again; pop ecx; ret
        c
    }

    /// The states of a thread running `code` from its start, as the walk's
    /// interpreter itself runs it, `n` instructions on.
    fn run_to(m: &Mem, n: u32) -> Regs {
        let read = |a: u32, buf: &mut [u8]| {
            let m = m.0.borrow();
            buf.copy_from_slice(&m[a as usize..a as usize + buf.len()]);
            true
        };
        let env = Env { read: &read, trap: (0x3_0000, 0x3_1000), alone: true, kernel: &NoObjects };
        let start = regs_at(CODE);
        let mut w = Walk::new(&start, &env);
        for _ in 0..n {
            w.step().expect("known instructions");
        }
        let (eip, gpr, eflags) = (w.eip, w.r, w.fl);
        let stored: Vec<(u32, u8)> =
            w.below.iter().copied().chain(w.above.iter().map(|e| (e.0, e.2))).collect();
        for (a, b) in stored {
            m.0.borrow_mut()[a as usize] = b;
        }
        let mut r = regs_at(eip);
        r.gpr = gpr;
        r.eflags = eflags;
        r
    }

    #[test]
    fn a_wait_with_a_delay_counted_on_the_stack_is_proven_from_anywhere_in_it() {
        // A pass is 4 * 400 + 11 instructions. From the second one on, ECX
        // holds what the delay leaves there.
        for n in (1611..1611 * 2).step_by(37).chain(1611..1640) {
            let m = Mem::new(&d3d_wait(400));
            m.w32(DATA, 7); // shown
            m.w32(DATA + 4, 9); // queued
            let r = run_to(&m, n);
            assert_eq!(m.walk(&r), Ok(()), "{n} instructions on, at +{:x}", r.eip - CODE);
            // The vertical blank's handler counts: the loop leaves.
            m.w32(DATA, 8);
            assert!(!m.proves(&r), "{n} instructions on: the blank came");
        }
    }

    #[test]
    fn a_proof_holds_until_a_register_or_a_byte_that_the_walk_used_changes() {
        for n in [1611, 1700, 2500, 3200] {
            let m = Mem::new(&d3d_wait(400));
            m.w32(DATA, 7);
            m.w32(DATA + 4, 9);
            let r = run_to(&m, n);
            let proof = m.with_env(|env| prove_wait_loop(&r, env)).expect("a wait");
            let holds = |r: &Regs| m.with_env(|env| proof.holds(r, env));
            assert!(holds(&r));
            for i in 0..8 {
                let mut other = r;
                other.gpr[i] ^= 1;
                assert!(!holds(&other), "register {i}");
            }
            for other in [
                Regs { eflags: r.eflags ^ ZF, ..r },
                Regs { eip: r.eip + 1, ..r },
                Regs { fs_base: 4, ..r },
            ] {
                assert!(!holds(&other));
            }
            // All of memory, a byte at a time: the code, both counts and the
            // stack from ESP up count, where the walk used them, and nothing
            // else does. Where the proof holds, so does the walk.
            let top = r.gpr[reg::ESP];
            let mut used = 0;
            for at in (CODE..CODE + 0x40).chain(DATA - 8..DATA + 16).chain(0x7F00..0x8040) {
                m.0.borrow_mut()[at as usize] ^= 0x55;
                if holds(&r) {
                    assert_eq!(m.walk(&r), Ok(()), "{n}: {at:x}");
                } else {
                    used += 1;
                    assert!(at >= top || at < 0x7F00, "{n}: below the stack pointer, {at:x}");
                }
                m.0.borrow_mut()[at as usize] ^= 0x55;
                assert!(holds(&r), "{n}: put back");
            }
            assert!(used > 40, "{n}: only {used} bytes");
            // Where its memory was is no RAM any more.
            let nothing = |_: u32, _: &mut [u8]| false;
            assert!(
                !proof.holds(
                    &r,
                    &Env { read: &nothing, trap: (0, 0), alone: true, kernel: &NoObjects }
                )
            );
        }
    }

    #[test]
    fn memory_that_changes_during_the_walk_is_no_proof() {
        // top: mov eax, [DATA]; mov eax, [DATA]; jmp top, and a device that
        // writes DATA each time it is read. EAX is replaced before each use.
        let mut c = vec![0xA1];
        c.extend(DATA.to_le_bytes());
        c.extend_from_within(..);
        c.extend([0xEB, 0xF4]);
        let m = Mem::new(&c);
        assert!(m.proves(&regs_at(CODE)));
        let reads = Cell::new(0u8);
        let read = |a: u32, buf: &mut [u8]| {
            buf[0] = m.0.borrow()[a as usize];
            if a == DATA {
                reads.set(reads.get() + 1);
                buf[0] = reads.get();
            }
            true
        };
        let env = Env { read: &read, trap: (0x3_0000, 0x3_1000), alone: true, kernel: &NoObjects };
        let walk = prove_wait_loop(&regs_at(CODE), &env);
        assert_eq!(walk, Err(Miss { why: Why::Changing, at: CODE }));
    }

    /// Spikeout's wait (000194b0 and its callers): a function that yields and
    /// says whether it did, called until a flag at DATA is set. The kernel's
    /// entry for NtYieldExecution is at DATA+8.
    fn yield_loop() -> Vec<u8> {
        let mut c = vec![0x83, 0x3D]; // top: cmp dword [DATA], 0
        c.extend(DATA.to_le_bytes());
        c.extend([0x00, 0x75, 0x07, 0xE8, 0x12, 0, 0, 0, 0xEB, 0xF0, 0xF4]); // jne out; call f; jmp top; out: hlt
        c.resize(0x20, 0x90);
        c.extend([0xFF, 0x15]); // f: call [DATA+8]
        c.extend((DATA + 8).to_le_bytes());
        c.extend([0x31, 0xC9, 0x3D, 0x24, 0, 0, 0x40, 0x0F, 0x95, 0xC1, 0x89, 0xC8, 0xC3]); // xor ecx, ecx; cmp eax, 0x40000024; setne cl; mov eax, ecx; ret
        c
    }

    #[test]
    fn a_loop_that_yields_is_proven_while_no_other_thread_is_ready() {
        let m = Mem::new(&yield_loop());
        m.w32(DATA + 8, 0x3_0000 + NT_YIELD_EXECUTION);
        let r = run_to(&m, 30);
        let with = |alone: bool| {
            let read = |a: u32, buf: &mut [u8]| {
                buf.copy_from_slice(&m.0.borrow()[a as usize..a as usize + buf.len()]);
                true
            };
            let env = Env { read: &read, trap: (0x3_0000, 0x3_1000), alone, kernel: &NoObjects };
            (prove_wait_loop(&r, &env), env.alone)
        };
        let (proof, _) = with(true);
        let proof = proof.expect("a wait");
        assert!(proof.yields);
        let (walk, _) = with(false);
        let at_call = CODE + 0x20;
        let ready = Miss { why: Why::Kernel(NT_YIELD_EXECUTION), at: at_call };
        assert_eq!(walk.map(|_| ()), Err(ready), "a thread is ready: it gives way");
        let holds = |alone: bool| {
            let read = |a: u32, buf: &mut [u8]| {
                buf.copy_from_slice(&m.0.borrow()[a as usize..a as usize + buf.len()]);
                true
            };
            proof.holds(
                &r,
                &Env { read: &read, trap: (0x3_0000, 0x3_1000), alone, kernel: &NoObjects },
            )
        };
        assert!(holds(true));
        assert!(!holds(false), "the proof needs no thread ready");
        m.w32(DATA, 1);
        assert!(!m.proves(&r), "the flag is set: it leaves");
        // Another kernel export at the same place is no proof.
        m.w32(DATA, 0);
        m.w32(DATA + 8, 0x3_0000 + 126);
        assert!(!m.proves(&regs_at(CODE)));
    }

    #[test]
    fn a_delay_that_ends_and_a_count_that_stays_on_the_stack_are_not_proven() {
        // The delay alone, left for good (into HLT): a count down is work.
        let m = Mem::new(&d3d_wait(400));
        m.w32(DATA + 4, 1);
        assert!(!m.proves(&run_to(&m, 100)), "nothing is queued: it goes on");
        // Too long for the walk.
        let m = Mem::new(&d3d_wait(4000));
        m.w32(DATA + 4, 9);
        assert!(!m.proves(&run_to(&m, 100)));
        // A time-out: each pass counts a caller's variable down.
        // top: add dword [esp+8], -1; jnz top; hlt
        let c = [0x83, 0x44, 0x24, 0x08, 0xFF, 0x75, 0xF9, 0xF4];
        let m = Mem::new(&c);
        m.w32(0x8008, 1_000_000);
        assert!(!m.proves(&regs_at(CODE)), "a time-out on the stack");
        m.w32(0x8008, 5);
        assert!(!m.proves(&regs_at(CODE)), "and one that runs out soon");
    }

    #[test]
    fn a_store_the_walk_undoes_is_allowed_on_the_stack_alone() {
        // top: xor dword [at], 1; jmp top. It is as it was every second time.
        let flip = |at: u32| {
            let mut c = vec![0x83, 0x35];
            c.extend(at.to_le_bytes());
            c.extend([0x01, 0xEB, 0xF7]);
            Mem::new(&c).proves(&regs_at(CODE))
        };
        assert!(flip(0x8000) && flip(0x8000 + STACK_ABOVE - 4));
        assert!(!flip(0x8000 + STACK_ABOVE), "past the stack's window");
        assert!(!flip(DATA), "a variable that others may look at");
    }

    #[test]
    fn a_lock_taken_and_given_back_in_one_pass_is_allowed_anywhere() {
        // top: test eax, eax; lock inc dword [DATA]; lock dec dword [DATA];
        // jmp top: a critical section's count, as the kernel's guest-code
        // enter and leave move it (TEST sets the flags INC keeps CF of).
        let mut c = vec![0x85, 0xC0, 0xF0, 0xFF, 0x05];
        c.extend(DATA.to_le_bytes());
        c.extend([0xF0, 0xFF, 0x0D]);
        c.extend(DATA.to_le_bytes());
        c.extend([0xEB, 0xEE]);
        let m = Mem::new(&c);
        m.w32(DATA, 0xFFFF_FFFF); // free, as RTL_CRITICAL_SECTION has it
        assert_eq!(m.walk(&regs_at(CODE)), Ok(()));
        // Taken and left taken: work others see.
        let mut c = vec![0x85, 0xC0, 0xF0, 0xFF, 0x05];
        c.extend(DATA.to_le_bytes());
        c.extend([0xEB, 0xF5]);
        let m = Mem::new(&c);
        assert_eq!(m.walk(&regs_at(CODE)).unwrap_err(), Miss { why: Why::Store, at: CODE + 2 });
    }

    #[test]
    fn xadd_and_cmpxchg_do_what_the_processor_does() {
        // xadd [DATA], ecx; mov edx, [DATA]; hlt
        let mut c = vec![0x0F, 0xC1, 0x0D];
        c.extend(DATA.to_le_bytes());
        c.extend([0x8B, 0x15]);
        c.extend(DATA.to_le_bytes());
        let m = Mem::new(&c);
        m.w32(DATA, 7);
        let mut r = regs_at(CODE);
        r.gpr[reg::ECX] = 5;
        let after = m.with_env(|env| {
            let mut r = r;
            for _ in 0..2 {
                r = step_once_stored(&r, env).unwrap().0;
            }
            r
        });
        // The step's store is the walk's own: the next load of the same walk
        // would see it, a new walk does not. ECX has the old value.
        assert_eq!(after.gpr[reg::ECX], 7);
        // cmpxchg [DATA], ecx: equal to EAX, ECX is stored and ZF set; not
        // equal, EAX gets the value and ZF is clear.
        let mut c = vec![0x0F, 0xB1, 0x0D];
        c.extend(DATA.to_le_bytes());
        let m = Mem::new(&c);
        m.w32(DATA, 3);
        for (eax, zf, eax_after, stored) in [(3, true, 3, Some(9)), (4, false, 3, None)] {
            let mut r = regs_at(CODE);
            r.gpr[reg::EAX] = eax;
            r.gpr[reg::ECX] = 9;
            let (after, bytes) = m.with_env(|env| step_once_stored(&r, env).unwrap());
            assert_eq!((after.eflags & ZF != 0, after.gpr[reg::EAX]), (zf, eax_after));
            let first = bytes.iter().find(|b| b.0 == DATA).map(|b| u32::from(b.1));
            assert_eq!(first, stored);
        }
    }

    #[test]
    fn code_on_the_stack_that_the_walk_stores_is_no_proof() {
        // A loop on the stack whose first instruction turns its second, a
        // NOP, into HLT: mov byte [0x8107], 0xF4; nop; jmp to the first.
        let m = Mem::new(&[]);
        let c = [0xC6, 0x05, 0x07, 0x81, 0, 0, 0xF4, 0x90, 0xEB, 0xF6];
        m.0.borrow_mut()[0x8100..0x8100 + c.len()].copy_from_slice(&c);
        let walk = m.walk(&regs_at(0x8100));
        assert_eq!(walk, Err(Miss { why: Why::Stale, at: 0x8107 }));
    }

    #[test]
    fn a_load_of_stack_the_walk_did_not_store_is_no_proof() {
        // mov eax, [esp-8]; jmp -6
        assert!(!Mem::new(&[0x8B, 0x44, 0x24, 0xF8, 0xEB, 0xFA]).proves(&regs_at(CODE)));
    }

    #[test]
    fn a_loop_polling_a_device_register_or_the_kernel_is_not_proven() {
        // mov eax, [0xFD003244]; test eax, eax; jz -9
        let c = [0xA1, 0x44, 0x32, 0x00, 0xFD, 0x85, 0xC0, 0x74, 0xF7];
        assert!(!Mem::new(&c).proves(&regs_at(CODE)), "a device register");
        // call [DATA] with a kernel entry there; test eax, eax; jz -10
        let mut c = vec![0xFF, 0x15];
        c.extend(DATA.to_le_bytes());
        c.extend([0x85, 0xC0, 0x74, 0xF6]);
        let m = Mem::new(&c);
        m.w32(DATA, 0x3_0010);
        assert!(!m.proves(&regs_at(CODE)), "a kernel call");
        // rdtsc; jmp -4
        assert!(
            !Mem::new(&[0x0F, 0x31, 0xEB, 0xFC]).proves(&regs_at(CODE)),
            "the time stamp counter"
        );
    }

    #[test]
    fn a_walk_that_is_no_proof_says_what_ended_it_and_where() {
        let miss = |code: &[u8]| {
            let m = Mem::new(code);
            m.w32(DATA, 0x3_0000 + 126);
            let miss = m.walk(&regs_at(CODE)).expect_err("no proof");
            (miss.why, miss.at - CODE)
        };
        let data = DATA.to_le_bytes();
        // nop; mov eax, [0xFD003244]
        assert_eq!(miss(&[0x90, 0xA1, 0x44, 0x32, 0, 0xFD]), (Why::Device(0xFD00_3244), 1));
        // mov eax, [0x10] (nothing there)
        assert_eq!(miss(&[0xA1, 0x10, 0, 0, 0]), (Why::Unmapped(0x10), 0));
        // nop; rdtsc
        assert_eq!(miss(&[0x90, 0x0F, 0x31]), (Why::Clock, 1));
        // cpuid, rcl eax, 5, and a call with a 16-bit operand
        assert_eq!(miss(&[0x0F, 0xA2]), (Why::Unknown(0x0FA2, 0), 0));
        assert_eq!(miss(&[0xC1, 0xD0, 0x05]), (Why::Unknown(0xC1, 2), 0));
        assert_eq!(miss(&[0x66, 0xE8]), (Why::Unknown(0x66E8, 0), 0));
        // a division by zero, and one whose result does not fit
        assert_eq!(miss(&[0xF7, 0xF1]), (Why::Unknown(0xF7, 6), 0));
        // mov edx, 1; mov ecx, 1; div ecx
        let c = [0xBA, 1, 0, 0, 0, 0xB9, 1, 0, 0, 0, 0xF7, 0xF1];
        assert_eq!(miss(&c), (Why::Unknown(0xF7, 6), 10));
        // mul ecx; jz: ZF is not defined. After mul ecx, jc is.
        assert_eq!(miss(&[0xF7, 0xE1, 0x74, 0xFC]), (Why::Undefined, 2));
        assert_eq!(miss(&[0xF7, 0xE1, 0x72, 0xFC, 0x0F, 0xA2]).0, Why::Unknown(0x0FA2, 0));
        // shl eax, 2; inc eax (it defines OF again); jo
        assert_eq!(miss(&[0xC1, 0xE0, 0x02, 0x70, 0]), (Why::Undefined, 3));
        assert_eq!(miss(&[0xC1, 0xE0, 0x02, 0x40, 0x70, 0, 0x0F, 0xA2]).1, 6);
        // div leaves CF undefined, and inc does not define it
        let c = [0xB9, 1, 0, 0, 0, 0xF7, 0xF1, 0x40, 0x72, 0];
        assert_eq!(miss(&c), (Why::Undefined, 8));
        // top: mov [DATA], eax; jmp top: a store outside the stack is no
        // proof when the code comes back without undoing it.
        assert_eq!(miss(&[&[0xA3], &data[..], &[0xEB, 0xF9]].concat()), (Why::Store, 0));
        // add dword [esp+4], 1; jmp -7: it comes back, the stack does not
        assert_eq!(miss(&[0x83, 0x44, 0x24, 0x04, 0x01, 0xEB, 0xF9]), (Why::Moved, 0));
        // mov eax, [esp-8]
        assert_eq!(miss(&[0x8B, 0x44, 0x24, 0xF8]), (Why::Stale, 0));
        // inc ecx; jmp -3
        assert_eq!(miss(&[0x41, 0xEB, 0xFD]), (Why::Moved, 0));
        assert_eq!(miss(&[0x90; 3000]), (Why::Long, 0));
        // nop; call [DATA], a kernel export: it ends at the call
        assert_eq!(miss(&[&[0x90, 0xFF, 0x15], &data[..]].concat()), (Why::Kernel(126), 1));
    }

    #[test]
    fn the_census_counts_each_reason_and_starts_again() {
        let mut c = SpinCensus::default();
        c.add(Ok(()));
        c.add::<()>(Err(Miss { why: Why::Store, at: 0x20 }));
        for _ in 0..2 {
            c.add::<()>(Err(Miss { why: Why::Clock, at: 0x10 }));
        }
        assert_eq!(
            c.take_line(),
            "samples 4 proven 1 looks 0 in 0 us | 2 rdtsc @00000010 | 1 store @00000020"
        );
        assert_eq!(c.take_line(), "samples 0 proven 0 looks 0 in 0 us");
    }

    #[test]
    fn straight_code_and_a_long_loop_are_not_proven() {
        // mov eax, 1; ret (to address 0: not RAM)
        assert!(!Mem::new(&[0xB8, 1, 0, 0, 0, 0xC3]).proves(&regs_at(CODE)));
        // more NOPs than the walk's length and a jump back
        let mut c = vec![0x90; 3000];
        c.extend([0xE9]);
        c.extend((-3005i32).to_le_bytes());
        assert!(!Mem::new(&c).proves(&regs_at(CODE)));
    }

    #[test]
    fn a_loop_that_comes_back_with_an_undefined_flag_it_uses_is_not_proven() {
        // top: jz +0; mov eax, 0; mul ecx; jmp top, from a state with ZF
        // clear. The first JZ uses the start's flag, and MUL leaves none.
        let c = [0x74, 0x00, 0xB8, 0, 0, 0, 0, 0xF7, 0xE1, 0xEB, 0xF5];
        let walk = Mem::new(&c).walk(&regs_at(CODE));
        assert_eq!(walk, Err(Miss { why: Why::Undefined, at: CODE }));
    }

    #[test]
    fn a_wait_that_reads_thread_data_through_fs_is_proven_until_it_changes() {
        // top: mov eax, fs:[0x28]; cmp dword [eax], 0; jz top; hlt
        let c = [0x64, 0xA1, 0x28, 0, 0, 0, 0x83, 0x38, 0x00, 0x74, 0xF5, 0xF4];
        let m = Mem::new(&c);
        m.w32(DATA + 0x128, DATA + 0x200);
        let mut r = regs_at(CODE);
        r.fs_base = DATA + 0x100;
        assert!(m.proves(&r));
        m.w32(DATA + 0x200, 1);
        assert!(!m.proves(&r));
    }

    /// Each instruction that has no test of its own, with random operands,
    /// as the host's processor runs it in KVM.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn the_instructions_do_what_the_processor_does() {
        use std::sync::Arc;
        use xb_cpu::{Cpu, Exit};
        use xb_cpu_kvm::{KvmCpu, testing as t};
        use xb_types::mem::PhysMem;

        const ROUNDS: u32 = 300;
        if let Err(why) = KvmCpu::probe() {
            println!("note: KVM is not usable here ({why}); test skipped");
            return;
        }
        let ram = xb_mem::Ram::new(t::RAM_SIZE).expect("guest RAM");
        let mut cpu = KvmCpu::new(ram.fd(), ram.size()).expect("KVM vCPU");
        let ram: Arc<dyn PhysMem> = Arc::new(ram);
        let mut h = t::Harness::new(&mut cpu as &mut dyn Cpu, Arc::clone(&ram));

        // (name, prefixes and opcode, the ModRM's reg field if it is fixed,
        // immediate bytes). `None`: a register, and no ModRM at all for the
        // forms with a register in the opcode, which are whole.
        let mut forms: Vec<(String, Vec<u8>, Option<u8>, usize)> = Vec::new();
        let mut add = |name: &str, op: &[u8], group: Option<u8>, imm: usize| {
            forms.push((format!("{name} {op:02x?}/{group:?}"), op.to_vec(), group, imm));
        };
        for op in (0u8..0x40).filter(|op| op & 7 < 4) {
            add("alu", &[op], None, 0);
            if op & 1 == 1 {
                add("alu 16", &[0x66, op], None, 0);
            }
        }
        for g in 0..8u8 {
            add("alu imm", &[0x80], Some(g), 1);
            add("alu imm", &[0x81], Some(g), 4);
            add("alu imm", &[0x83], Some(g), 1);
            add("alu imm 16", &[0x66, 0x81], Some(g), 2);
            add("alu imm 16", &[0x66, 0x83], Some(g), 1);
            for op in [0xC0u8, 0xC1] {
                add("shift imm", &[op], Some(g), 1);
                add("shift 1", &[op + 0x10], Some(g), 0);
                add("shift cl", &[op + 0x12], Some(g), 0);
            }
            add("shift imm 16", &[0x66, 0xC1], Some(g), 1);
            add("shift 1 16", &[0x66, 0xD1], Some(g), 0);
        }
        for g in 2..4u8 {
            add("not, neg", &[0xF6], Some(g), 0);
            add("not, neg", &[0xF7], Some(g), 0);
            add("not, neg 16", &[0x66, 0xF7], Some(g), 0);
        }
        for g in 4..8u8 {
            add("mul, div", &[0xF7], Some(g), 0);
        }
        for g in 0..2u8 {
            add("inc, dec", &[0xFE], Some(g), 0);
            add("inc, dec", &[0xFF], Some(g), 0);
            add("inc, dec 16", &[0x66, 0xFF], Some(g), 0);
        }
        add("test imm", &[0xF6], Some(0), 1);
        add("test imm", &[0xF7], Some(0), 4);
        add("test imm 16", &[0x66, 0xF7], Some(0), 2);
        add("imul", &[0x69], None, 4);
        add("imul", &[0x6B], None, 1);
        add("imul", &[0x0F, 0xAF], None, 0);
        add("mov imm 16", &[0x66, 0xC7], Some(0), 2);
        for op in [0x84u8, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x8B] {
            add("test, xchg, mov", &[op], None, 0);
            if op & 1 == 1 {
                add("test, xchg, mov 16", &[0x66, op], None, 0);
            }
        }
        for cc in 0..16u8 {
            add("cmov", &[0x0F, 0x40 + cc], None, 0);
            add("set", &[0x0F, 0x90 + cc], Some(0), 0);
        }
        for op in [0xA4u8, 0xAC] {
            add("double shift imm", &[0x0F, op], None, 1);
            add("double shift cl", &[0x0F, op + 1], None, 0);
        }
        for op in [0xB6u8, 0xB7, 0xBE, 0xBF] {
            add("movzx, movsx", &[0x0F, op], None, 0);
        }
        add("bt imm", &[0x0F, 0xBA], Some(4), 1);
        let with_modrm = forms.len();
        for i in (0..8u8).filter(|&i| i != 4) {
            for op in [0x40u8, 0x48] {
                forms.push((format!("inc, dec r{i}"), vec![op + i], None, 0));
                forms.push((format!("inc, dec 16 r{i}"), vec![0x66, op + i], None, 0));
            }
            if i != 0 {
                forms.push((format!("xchg eax, r{i}"), vec![0x90 + i], None, 0));
            }
            forms.push((format!("bswap r{i}"), vec![0x0F, 0xC8 + i], None, 0));
            forms.push((format!("bt r{i}, r1"), vec![0x0F, 0xA3, 0xC8 + i], None, 0));
            forms.push((format!("mov 16 r{i}"), vec![0x66, 0xB8 + i], None, 2));
        }
        for op in [0x98u8, 0x99, 0xF5, 0xF8, 0xF9] {
            forms.push((format!("{op:02x}"), vec![op], None, 0));
        }
        for op in [0xA1u8, 0xA3] {
            let at = [0x10, 0, 0, 0];
            forms.push((format!("fs {op:02x}"), [&[0x64, op], &at[..]].concat(), None, 0));
            forms.push((format!("fs 16 {op:02x}"), [&[0x66, 0x64, op], &at[..]].concat(), None, 0));
        }

        let mut x = 0x2545_F491u32;
        let mut random = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let mut value = move || {
            let (r, kind) = (random(), random() % 6);
            match kind {
                0 => [0, 1, u32::MAX, 0x8000_0000, 0x7FFF_FFFF, 0x80, 0xFF, 0x8000][r as usize % 8],
                1 => r % 64,
                2 => (r as i32 >> 24) as u32,
                _ => r,
            }
        };
        let (mut compared, mut never) = (0u32, Vec::new());
        for (n, (name, op, group, imm)) in forms.iter().enumerate() {
            let mut of_this = 0u32;
            for round in 0..ROUNDS {
                let mut ctx = h.context();
                let top = ctx.regs.gpr[reg::ESP];
                for i in (0..8).filter(|&i| i != reg::ESP) {
                    ctx.regs.gpr[i] = value();
                }
                if round % 2 == 0 {
                    // divisions that fit, also where the sign is extended
                    ctx.regs.gpr[reg::EDX] = [0, u32::MAX, 1][value() as usize % 3];
                }
                ctx.regs.eflags |= value() & FLAGS;
                ctx.regs.fs_base = top;
                for at in (0..64).step_by(4) {
                    ram.write_u32(top + at, value());
                }
                let mut code = op.clone();
                if n < with_modrm {
                    let regf = group.unwrap_or_else(|| [0, 1, 2, 3, 5, 6, 7][value() as usize % 7]);
                    if value().is_multiple_of(2) {
                        code.extend([0x44 | regf << 3, 0x24, (value() % 60) as u8]); // [esp+n]
                    } else {
                        let rm = [0, 1, 2, 3, 5, 6, 7][value() as usize % 7];
                        code.push(0xC0 | regf << 3 | rm);
                    }
                }
                for _ in 0..*imm {
                    code.push(value() as u8);
                }
                let len = code.len() as u32;
                code.push(0xE9); // jmp to the end of the run
                code.extend(t::RETURN_VA.wrapping_sub(t::CODE_VA + len + 5).to_le_bytes());
                h.load(&code);

                let start = ctx.regs;
                let read = |a: u32, buf: &mut [u8]| ram.read(a, buf);
                let trap = (t::TRAP_VA, t::TRAP_VA + t::TRAP_LEN);
                let env = Env { read: &read, trap, alone: false, kernel: &NoObjects };
                let mut w = Walk::new(&start, &env);
                if w.step().is_err() {
                    continue; // not known, or an exception
                }
                let mut expected = [0u8; 64];
                assert!(ram.read(top, &mut expected));
                for &(at, _, is) in &w.above {
                    if at - top < 64 {
                        expected[(at - top) as usize] = is;
                    }
                }
                let what = format!("{name}: {code:02x?} from {start:x?}");
                assert_eq!(w.eip, t::CODE_VA + len, "{what}");
                assert_eq!(h.run(&mut ctx), Exit::Trap, "{what}");
                assert_eq!(w.r, ctx.regs.gpr, "{what}");
                let defined = FLAGS & !w.undef;
                assert_eq!(w.fl & defined, ctx.regs.eflags & defined, "flags: {what}");
                let mut found = [0u8; 64];
                assert!(ram.read(top, &mut found));
                assert_eq!(expected, found, "memory: {what}");
                of_this += 1;
            }
            compared += of_this;
            if of_this < ROUNDS / 10 {
                never.push(name.clone());
            }
        }
        println!("{compared} cases of {} forms compared, too few of {never:?}", forms.len());
        assert!(never.is_empty(), "hardly compared: {never:?}");
    }

    #[test]
    fn the_flags_are_those_of_the_processor() {
        // (kind, a, b, bits) -> flags, from the instruction set reference
        let read = |_: u32, _: &mut [u8]| false;
        let env = Env { read: &read, trap: (0, 0), alone: true, kernel: &NoObjects };
        let mut w = Walk::new(&Regs::default(), &env);
        let mut flags = |kind, a, b, bits| {
            w.fl = 0;
            let v = w.alu(kind, a, b, bits);
            (v, w.fl)
        };
        assert_eq!(flags(5, 5, 9, 32), (0xFFFF_FFFC, CF | SF | PF));
        assert_eq!(flags(5, 9, 9, 32), (0, ZF | PF));
        assert_eq!(flags(5, 0x8000_0000, 1, 32), (0x7FFF_FFFF, OF | PF));
        assert_eq!(flags(0, 0x7F, 1, 8), (0x80, OF | SF));
        assert_eq!(flags(0, 0xFF, 1, 8), (0, CF | ZF | PF));
        assert_eq!(flags(4, 0xF0, 0x0F, 8), (0, ZF | PF));
        assert_eq!(flags(6, 3, 1, 32), (2, 0));
    }
}

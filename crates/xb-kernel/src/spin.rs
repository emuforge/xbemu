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
//! * anywhere else, only the bytes already there.
//!
//! Device registers are not RAM, so a loop that polls one is never proven,
//! and neither is one that reads the time stamp counter or calls the kernel.
//!
//! The kernel does not stake a session on the proof: a thread it holds is
//! run for real every `SPIN_RUN_EVERY` all the same, so a proof that is
//! wrong costs a pause and not the title.

use std::cell::Cell;
use std::collections::HashMap;

use xb_cpu::{Regs, reg};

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

/// What the prover needs of the machine.
pub(crate) struct Env<'a> {
    /// Copies guest RAM at an address into the buffer; `false` where no RAM
    /// is mapped (a device's registers, a free page).
    pub read: &'a dyn Fn(u32, &mut [u8]) -> bool,
    /// The kernel's entry addresses, `[start, end)`: code there is not guest
    /// code.
    pub trap: (u32, u32),
}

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
}

impl SpinCensus {
    /// Counts a walk.
    pub fn add(&mut self, walk: Result<(), Miss>) {
        self.samples += 1;
        match walk {
            Ok(()) => self.proven += 1,
            Err(m) => *self.misses.entry((m.why, m.at)).or_default() += 1,
        }
    }

    /// The counts since the last call as a line, the most frequent first.
    pub fn take_line(&mut self) -> String {
        let c = std::mem::take(self);
        let mut misses: Vec<_> = c.misses.into_iter().collect();
        misses.sort_unstable_by_key(|&(k, n)| (std::cmp::Reverse(n), k));
        let mut line = format!("samples {} proven {}", c.samples, c.proven);
        for ((why, at), n) in misses {
            line.push_str(&format!(" | {n} {why} @{at:08x}"));
        }
        line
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
pub(crate) fn prove_wait_loop(regs: &Regs, env: &Env) -> Result<(), Miss> {
    let mut w = Walk::new(regs, env);
    let mut came_back = false;
    let mut before = regs.eip;
    for _ in 0..MAX_STEPS {
        let at = w.eip;
        w.step().map_err(|why| {
            let at = if matches!(why, Why::Kernel(_)) { before } else { at };
            Miss { why, at }
        })?;
        before = at;
        if w.eip == regs.eip {
            if w.is_as_at_the_start(regs) {
                return Ok(());
            }
            came_back = true;
        }
    }
    Err(Miss { why: if came_back { Why::Moved } else { Why::Long }, at: regs.eip })
}

/// An operand a ModRM byte names.
#[derive(Clone, Copy)]
enum Rm {
    Reg(usize),
    Mem(u32),
}

/// The flags' bit in `Walk::used` and `Walk::replaced`.
const FLAGS_BIT: usize = 8;

struct Walk<'a> {
    /// The registers: through `rd` and `wr`, which note what is used.
    r: [u32; 8],
    eip: u32,
    fl: u32,
    /// What the walk used as it was at the start, and what it replaced
    /// before using it: a bit a register, and [`FLAGS_BIT`].
    used: Cell<u16>,
    replaced: u16,
    env: &'a Env<'a>,
    /// The stack pointer at the start: stores below it are kept in `below`.
    top: u32,
    /// The bytes stored below `top`, one entry an address, in address order
    /// (so two walks' stacks compare equal when they hold the same).
    below: Vec<(u32, u8)>,
    /// The bytes changed from `top` up, one entry an address, in address
    /// order: what is there at the start and what the walk stored last.
    above: Vec<(u32, u8, u8)>,
}

impl<'a> Walk<'a> {
    fn new(regs: &Regs, env: &'a Env<'a>) -> Self {
        Self {
            r: regs.gpr,
            eip: regs.eip,
            fl: regs.eflags,
            used: Cell::new(0),
            replaced: 0,
            env,
            top: regs.gpr[reg::ESP],
            below: Vec::new(),
            above: Vec::new(),
        }
    }

    /// Whether everything the code used of the state at the start is as it
    /// was then.
    fn is_as_at_the_start(&self, regs: &Regs) -> bool {
        let used = |bit: usize| self.used.get() & 1 << bit != 0;
        (0..8).all(|i| self.r[i] == regs.gpr[i] || (i != reg::ESP && !used(i)))
            && (!used(FLAGS_BIT) || (self.fl ^ regs.eflags) & FLAGS == 0)
            && self.above.iter().all(|&(_, was, is)| was == is)
    }

    /// A register (or the flags) is used.
    fn note_use(&self, bit: usize) {
        self.used.set(self.used.get() | (1 << bit & !self.replaced));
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
        let mut b = [0u8];
        (self.env.read)(self.eip, &mut b).then_some(()).ok_or(not_ram(self.eip))?;
        self.eip = self.eip.wrapping_add(1);
        Ok(b[0])
    }

    fn fetch32(&mut self) -> Result<u32, Why> {
        let mut v = 0u32;
        for i in 0..4 {
            v |= u32::from(self.fetch8()?) << (8 * i);
        }
        Ok(v)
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
                if let Ok(i) = stored {
                    self.above[i].2
                } else {
                    let mut b = [0u8];
                    (self.env.read)(at, &mut b).then_some(()).ok_or(not_ram(at))?;
                    b[0]
                }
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
            if self.is_below(at) {
                match self.below.binary_search_by_key(&at, |e| e.0) {
                    Ok(i) => self.below[i].1 = b,
                    Err(i) => self.below.insert(i, (at, b)),
                }
            } else if self.is_above(at) {
                match self.above.binary_search_by_key(&at, |e| e.0) {
                    Ok(i) => self.above[i].2 = b,
                    Err(_) if now[0] == b => {}
                    Err(i) => self.above.insert(i, (at, now[0], b)),
                }
            } else if now[0] != b {
                return Err(Why::Store);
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
        Ok((regf, Rm::Mem(addr)))
    }

    fn get(&self, rm: Rm, bits: u32) -> Result<u32, Why> {
        match rm {
            Rm::Reg(i) if bits == 8 => Ok(self.reg8(i)),
            Rm::Reg(i) => Ok(self.rd(i)),
            Rm::Mem(a) => self.load(a, bits / 8),
        }
    }

    fn set(&mut self, rm: Rm, bits: u32, v: u32) -> Result<(), Why> {
        match rm {
            Rm::Reg(i) if bits == 8 => self.set_reg8(i, v),
            Rm::Reg(i) => self.wr(i, v),
            Rm::Mem(a) => self.store(a, bits / 8, v)?,
        }
        Ok(())
    }

    fn get_reg(&self, i: usize, bits: u32) -> u32 {
        if bits == 8 { self.reg8(i) } else { self.rd(i) }
    }

    fn set_reg(&mut self, i: usize, bits: u32, v: u32) {
        if bits == 8 { self.set_reg8(i, v) } else { self.wr(i, v) }
    }

    fn imm(&mut self, bits: u32) -> Result<u32, Why> {
        if bits == 8 { Ok(u32::from(self.fetch8()?)) } else { self.fetch32() }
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
        let mask = if bits == 8 { 0xFFu64 } else { 0xFFFF_FFFF };
        let sign = 1u64 << (bits - 1);
        let (a, b) = (u64::from(a) & mask, u64::from(b) & mask);
        let c = u64::from(self.fl & CF != 0);
        if matches!(kind, 2 | 3) {
            self.note_use(FLAGS_BIT); // ADC and SBB add the carry
        }
        self.note_replace(FLAGS_BIT);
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
        self.fl &= !FLAGS;
        if cf {
            self.fl |= CF;
        }
        if of {
            self.fl |= OF;
        }
        self.result_flags(res, sign);
        res as u32
    }

    /// ZF, SF and PF of a result.
    fn result_flags(&mut self, res: u64, sign: u64) {
        self.fl &= !(ZF | SF | PF);
        if res == 0 {
            self.fl |= ZF;
        }
        if res & sign != 0 {
            self.fl |= SF;
        }
        if (res as u8).count_ones().is_multiple_of(2) {
            self.fl |= PF;
        }
    }

    /// A condition code (the low four bits of Jcc and SETcc).
    fn cond(&self, cc: u8) -> bool {
        self.note_use(FLAGS_BIT);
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
    /// store it does not allow or memory that is not RAM.
    fn step(&mut self) -> Result<(), Why> {
        let op = self.fetch8()?;
        let unknown = |group: usize| Why::Unknown(u32::from(op), group as u8);
        // byte forms have bit 0 clear in every block used here
        let bits = if op & 1 == 0 { 8 } else { 32 };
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
                // INC and DEC leave CF alone: it is still the one before
                self.note_use(FLAGS_BIT);
                let i = usize::from(op & 7);
                let cf = self.fl & CF;
                let v = self.alu(if op < 0x48 { 0 } else { 5 }, self.rd(i), 1, 32);
                self.wr(i, v);
                self.fl = (self.fl & !CF) | cf;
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
                self.wr(regf, a);
            }
            0x90 => {}
            0xF3 => (self.fetch8()? == 0x90).then_some(()).ok_or(unknown(0))?, // PAUSE
            0xA0 | 0xA1 => {
                let a = self.fetch32()?;
                let v = self.load(a, bits / 8)?;
                self.set_reg(reg::EAX, bits, v);
            }
            0xA2 | 0xA3 => {
                let a = self.fetch32()?;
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
                let v = self.fetch32()?;
                self.wr(usize::from(op & 7), v);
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
                (regf == 0).then_some(()).ok_or(unknown(regf))?; // TEST
                let b = self.imm(bits)?;
                self.alu(4, self.get(rm, bits)?, b, bits);
            }
            0xFF => {
                let (regf, rm) = self.modrm()?;
                let v = self.get(rm, 32)?;
                match regf {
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
            let read = |a: u32, buf: &mut [u8]| {
                let m = self.0.borrow();
                let (a, n) = (a as usize, buf.len());
                if a < 0x1000 || a + n > m.len() {
                    return false;
                }
                buf.copy_from_slice(&m[a..a + n]);
                true
            };
            prove_wait_loop(regs, &Env { read: &read, trap: (0x3_0000, 0x3_1000) })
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
        let env = Env { read: &read, trap: (0x3_0000, 0x3_1000) };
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
        // cpuid, then F7 /2 (NOT) and FF /0 (INC) on EAX
        assert_eq!(miss(&[0x0F, 0xA2]), (Why::Unknown(0x0FA2, 0), 0));
        assert_eq!(miss(&[0xF7, 0xD0]), (Why::Unknown(0xF7, 2), 0));
        assert_eq!(miss(&[0xFF, 0xC0]), (Why::Unknown(0xFF, 0), 0));
        // mov [DATA], eax
        assert_eq!(miss(&[&[0xA3], &data[..]].concat()), (Why::Store, 0));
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
        c.add(Err(Miss { why: Why::Store, at: 0x20 }));
        for _ in 0..2 {
            c.add(Err(Miss { why: Why::Clock, at: 0x10 }));
        }
        assert_eq!(c.take_line(), "samples 4 proven 1 | 2 rdtsc @00000010 | 1 store @00000020");
        assert_eq!(c.take_line(), "samples 0 proven 0");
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
    fn the_flags_are_those_of_the_processor() {
        // (kind, a, b, bits) -> flags, from the instruction set reference
        let read = |_: u32, _: &mut [u8]| false;
        let env = Env { read: &read, trap: (0, 0) };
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

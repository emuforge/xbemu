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

/// Maximum simultaneously changed bytes outside the stack window a wait-loop
/// walk may hold before bailing out early: a real wait loop only modifies a
/// handful of lock or clock bytes at once (or rewrites unchanged bytes), while
/// video decoders and frame work mutate dozens to hundreds of bytes.
const MAX_OUTSIDE_CHANGED_BYTES: usize = 32;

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
    /// The performance counter now (`KeQueryPerformanceCounter`).
    fn perf_counter(&self) -> u64;
    /// The guest's time-stamp counter now, as `RDTSC` reads it; `None`
    /// where the kernel does not know it ([`Clock::Tsc`]).
    fn tsc(&self) -> Option<u64> {
        None
    }
    /// A device register's value, if reading it changes nothing
    /// (`Platform::walk_read`). None by default: no devices.
    fn device_read(&self, _pa: u32, _size: u8) -> Option<u32> {
        None
    }
    /// The device state a write sets, if that is all it does
    /// (`Platform::walk_write`).
    fn device_write(
        &self,
        _pa: u32,
        _size: u8,
        _value: u32,
        _state: &dyn Fn(u64) -> Option<u64>,
    ) -> Option<Vec<(u64, u64)>> {
        None
    }
    /// A device's state now (`Platform::walk_state`).
    fn device_state(&self, _key: u64) -> u64 {
        0
    }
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
    fn perf_counter(&self) -> u64 {
        0
    }
}

/// The clock a walk reads: one of them, which the time in its proof counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum Clock {
    /// `KeQueryPerformanceCounter`.
    #[default]
    Perf,
    /// `RDTSC`, the processor's time-stamp counter.
    Tsc,
}

/// The clock's reading now, if the kernel knows it.
fn reading(kernel: &dyn KernelView, clock: Clock) -> Option<u64> {
    match clock {
        Clock::Perf => Some(kernel.perf_counter()),
        Clock::Tsc => kernel.tsc(),
    }
}

/// The exports the walk takes, by ordinal.
const KE_DELAY_EXECUTION_THREAD: u32 = 99;
const KE_QUERY_PERFORMANCE_COUNTER: u32 = 126;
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
    /// It reads a clock the kernel cannot say, or a second clock.
    Clock,
    /// It uses a value the clock gave in an instruction the walk does not
    /// follow time through: the opcode (`0x0Fxx` for a two-byte one).
    Time(u32),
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
            Self::Clock => f.write_str("clock"),
            Self::Time(op) => write!(f, "time {op:02x}"),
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
    /// Of the looks: the last proof held, a new one was made, or why none.
    pub look_held: u32,
    pub look_proven: u32,
    pub look_misses: HashMap<(Why, u32), u32>,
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
        let mut look_misses: Vec<_> = c.look_misses.into_iter().collect();
        look_misses.sort_unstable_by_key(|&(k, n)| (std::cmp::Reverse(n), k));
        line.push_str(&format!(" (held {} proven {}", c.look_held, c.look_proven));
        for ((why, at), n) in look_misses.into_iter().take(6) {
            line.push_str(&format!(", {n} {why} @{at:08x}"));
        }
        line.push(')');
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
    /// It read the clock: the last reading of it for which it is the same
    /// walk, and which clock that is.
    pub until: Option<u64>,
    pub clock: Clock,
    /// The instructions it went through, in address order (to check a
    /// proof that holds until a time: the thread stays in them).
    pub path: Vec<u32>,
    /// The device registers it read and what they read, and the device
    /// state its writes set (by key) as it was at the start.
    device_reads: Vec<(u32, u8, u32)>,
    device_state: Vec<(u64, u64)>,
    /// The lines of code it ran, whole.
    code: Vec<(u32, [u8; LINE as usize])>,
    /// Clock-derived 32-bit stores outside the stack window (`(va, lin, check_le)`),
    /// materialized into guest RAM on wait wakeup so ISRs, DPCs and other threads
    /// observe the current clock value. When `check_le` is true, the pass read the
    /// cell before overwriting it (a monotonic "last reading" cache) and `holds`
    /// requires the stored word to remain `<= lin.eval(now)`.
    pub clock_writes: Vec<(u32, Lin, bool)>,
}

impl Proof {
    /// Whether every byte the walk read is RAM, with the value it used:
    /// runs of addresses (they are in order) read at once.
    fn read_holds(&self, env: &Env) -> bool {
        let mut buf = [0u8; 256];
        let mut i = 0;
        while i < self.read.len() {
            let start = self.read[i].0;
            let mut n = 1;
            while i + n < self.read.len()
                && n < buf.len()
                && self.read[i + n].0 == start.wrapping_add(n as u32)
            {
                n += 1;
            }
            let slice = &mut buf[..n];
            if !(env.read)(start, slice) {
                return false;
            }
            if !self.read[i..i + n]
                .iter()
                .zip(slice.iter())
                .all(|(&(_, was), &b)| was.is_none_or(|w| w == b))
            {
                return false;
            }
            i += n;
        }
        true
    }

    /// Whether the walk from `regs` would be the same now.
    pub fn holds(&self, regs: &Regs, env: &Env) -> bool {
        self.regs.eip == regs.eip
            && self.regs == *regs
            && (env.alone || !self.yields)
            && self.handles.iter().all(|&(h, o)| env.kernel.object(h) == o)
            && (self.releases.is_empty() || !env.kernel.outranked())
            && self.releases.iter().all(|&o| !env.kernel.waited(o))
            && !(self.alertable && env.kernel.apc_pending())
            && self
                .until
                .is_none_or(|until| reading(env.kernel, self.clock).is_some_and(|t| t <= until))
            && self.device_reads.iter().all(|&(pa, n, v)| env.kernel.device_read(pa, n) == Some(v))
            && self.device_state.iter().all(|&(k, was)| env.kernel.device_state(k) == was)
            && self.code.iter().all(|(line, bytes)| {
                let mut now = [0u8; LINE as usize];
                (env.read)(*line, &mut now) && now == *bytes
            })
            && self.clock_writes.iter().all(|&(a, l, check_le)| {
                if !check_le {
                    return true;
                }
                let mut b = [0u8; 4];
                let Some(now) = reading(env.kernel, self.clock) else {
                    return false;
                };
                (env.read)(a, &mut b) && u32::from_le_bytes(b) <= l.eval(now)
            })
            && self.read_holds(env)
    }
}

/// Bytes of RAM the walk reads at once, and lines it keeps, by address
/// ([`Walk::byte`]).
const LINE: u32 = 64;
const LINES: usize = 64;

/// Device registers are from here up (`docs/architecture.md`).
const DEVICES: u32 = 0xFD00_0000;

/// Why an address that is not RAM ends the walk.
fn not_ram(a: u32) -> Why {
    if a >= DEVICES { Why::Device(a) } else { Why::Unmapped(a) }
}

/// A volatile-memory counter delay loop (`inc/dec/add/sub dword [ea], step;
/// cmp dword [ea], bound; jcc eip`), paced at the console's 6 cycles per pass
/// (90/11 ns at 733.33 MHz) so timing-sensitive busy delays take real console
/// time instead of finishing microseconds too early on a fast host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DelayLoop {
    /// Loop entry EIP.
    pub eip: u32,
    /// Guest virtual address of the 32-bit counter in RAM.
    pub ea: u32,
    /// Per-pass increment/decrement applied to `[ea]`.
    pub step: i32,
    /// Bound register index (`Some(reg)`) or immediate (`None`).
    bound_reg: Option<usize>,
    /// Immediate bound when `bound_reg` is `None`.
    bound_imm: u32,
    /// x86 condition code nibble (`0x2` JB, `0x3` JNB, `0x5` JNZ, `0x6` JBE,
    /// `0x7` JNBE, `0xC` JL, `0xD` JNL, `0xE` JLE, `0xF` JNLE).
    cc: u8,
}

impl DelayLoop {
    /// Remaining iterations (including the final exiting pass) from `count`,
    /// or `0` if the loop diverges or wraps across the comparison domain.
    pub fn remaining_passes(&self, regs: &Regs, count: u32) -> u32 {
        let bound = match self.bound_reg {
            Some(r) => regs.gpr[r],
            None => self.bound_imm,
        };
        let s = i64::from(self.step);
        if self.cc == 0x5 {
            return if s == 1 {
                bound.wrapping_sub(count)
            } else if s == -1 {
                count.wrapping_sub(bound)
            } else {
                0
            };
        }
        let (sign, equal, up) = match self.cc {
            0x2 => (false, false, true),  // JB
            0x6 => (false, true, true),   // JBE
            0xC => (true, false, true),   // JL
            0xE => (true, true, true),    // JLE
            0x7 => (false, false, false), // JNBE
            0x3 => (false, true, false),  // JNB
            0xF => (true, false, false),  // JNLE
            0xD => (true, true, false),   // JNL
            _ => return 0,
        };
        let c = if sign { i64::from(count as i32) } else { i64::from(count) };
        let b = if sign { i64::from(bound as i32) } else { i64::from(bound) };
        let far = if up { b - c } else { c - b };
        let by = if up { s } else { -s };
        if by < 0 && (far - by > 0 || (equal && far == by)) {
            return 0;
        }
        let n = if by > 0 && (far > 0 || (equal && far == 0)) {
            if equal { far / by + 1 } else { (far + by - 1) / by }
        } else {
            1
        };
        let last = c + n * s;
        let (lo, hi) = if sign {
            (i64::from(i32::MIN), i64::from(i32::MAX))
        } else {
            (0, i64::from(u32::MAX))
        };
        if last < lo || last > hi || n > i64::from(u32::MAX) {
            return 0;
        }
        n as u32
    }
}

/// Decodes a 32-bit memory ModRM/SIB operand from `code[*i..]`, returning
/// `(reg_field, effective_address)` or `None` for register operands or bounds.
fn decode_mem32(code: &[u8], i: &mut usize, gpr: &[u32; 8]) -> Option<(u8, u32)> {
    let modrm = *code.get(*i)?;
    *i += 1;
    let m = modrm >> 6;
    let regf = (modrm >> 3) & 7;
    let rm = modrm & 7;
    if m == 3 {
        return None;
    }
    let read_disp = |code: &[u8], i: &mut usize, m: u8| -> Option<u32> {
        match m {
            0 => Some(0),
            1 => {
                let d = *code.get(*i)? as i8 as i32 as u32;
                *i += 1;
                Some(d)
            }
            2 => {
                let b = code.get(*i..*i + 4)?;
                *i += 4;
                Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
            _ => None,
        }
    };
    let ea = if rm == 4 {
        let sib = *code.get(*i)?;
        *i += 1;
        let scale = 1u32 << (sib >> 6);
        let index = usize::from((sib >> 3) & 7);
        let base = usize::from(sib & 7);
        let idx_val = if index == 4 { 0 } else { gpr[index].wrapping_mul(scale) };
        if m == 0 && base == 5 {
            let b = code.get(*i..*i + 4)?;
            *i += 4;
            idx_val.wrapping_add(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        } else {
            let disp = read_disp(code, i, m)?;
            gpr[base].wrapping_add(idx_val).wrapping_add(disp)
        }
    } else if m == 0 && rm == 5 {
        let b = code.get(*i..*i + 4)?;
        *i += 4;
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    } else {
        let disp = read_disp(code, i, m)?;
        gpr[usize::from(rm)].wrapping_add(disp)
    };
    Some((regf, ea))
}

/// Checks whether the code at `regs.eip` is a 3-instruction volatile-memory
/// counter delay loop (`inc/dec/add/sub dword [mem]`, `cmp dword [mem], reg/imm`,
/// `jcc eip`).
pub(crate) fn prove_delay_loop(
    regs: &Regs,
    read: &dyn Fn(u32, &mut [u8]) -> bool,
) -> Option<DelayLoop> {
    let mut buf = [0u8; 36];
    let mut len = buf.len();
    while len > 0 && !read(regs.eip, &mut buf[..len]) {
        len -= 1;
    }
    let code = &buf[..len];
    let mut i = 0usize;

    // Instruction 0: inc/dec/add/sub dword [mem] (no lock, no fs/gs/16-bit).
    let op0 = *code.get(i)?;
    i += 1;
    let (ea, step) = match op0 {
        0xFF => {
            let (regf, ea) = decode_mem32(code, &mut i, &regs.gpr)?;
            match regf {
                0 => (ea, 1),
                1 => (ea, -1),
                _ => return None,
            }
        }
        0x81 => {
            let (regf, ea) = decode_mem32(code, &mut i, &regs.gpr)?;
            let b = code.get(i..i + 4)?;
            i += 4;
            let imm = i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            match regf {
                0 => (ea, imm),
                5 => (ea, imm.wrapping_neg()),
                _ => return None,
            }
        }
        0x83 => {
            let (regf, ea) = decode_mem32(code, &mut i, &regs.gpr)?;
            let imm = i32::from(*code.get(i)? as i8);
            i += 1;
            match regf {
                0 => (ea, imm),
                5 => (ea, imm.wrapping_neg()),
                _ => return None,
            }
        }
        _ => return None,
    };
    if step == 0 {
        return None;
    }

    // Instruction 1: cmp dword [ea], reg/imm.
    let op1 = *code.get(i)?;
    i += 1;
    let (ea2, bound_reg, bound_imm) = match op1 {
        0x81 => {
            let (regf, ea2) = decode_mem32(code, &mut i, &regs.gpr)?;
            if regf != 7 {
                return None;
            }
            let b = code.get(i..i + 4)?;
            i += 4;
            (ea2, None, u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        0x83 => {
            let (regf, ea2) = decode_mem32(code, &mut i, &regs.gpr)?;
            if regf != 7 {
                return None;
            }
            let imm = *code.get(i)? as i8 as i32 as u32;
            i += 1;
            (ea2, None, imm)
        }
        0x39 => {
            let (regf, ea2) = decode_mem32(code, &mut i, &regs.gpr)?;
            (ea2, Some(usize::from(regf)), 0)
        }
        _ => return None,
    };
    if ea2 != ea {
        return None;
    }

    // Instruction 2: jcc back to regs.eip.
    let op2 = *code.get(i)?;
    i += 1;
    let (cc, target) = match op2 {
        0x72 | 0x73 | 0x75 | 0x76 | 0x77 | 0x7C | 0x7D | 0x7E | 0x7F => {
            let rel = *code.get(i)? as i8 as i32 as u32;
            i += 1;
            (op2 & 0x0F, regs.eip.wrapping_add(i as u32).wrapping_add(rel))
        }
        0x0F => {
            let op3 = *code.get(i)?;
            i += 1;
            if !matches!(op3, 0x82 | 0x83 | 0x85 | 0x86 | 0x87 | 0x8C | 0x8D | 0x8E | 0x8F) {
                return None;
            }
            let b = code.get(i..i + 4)?;
            i += 4;
            let rel = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            (op3 & 0x0F, regs.eip.wrapping_add(i as u32).wrapping_add(rel))
        }
        _ => return None,
    };
    if target != regs.eip {
        return None;
    }
    Some(DelayLoop { eip: regs.eip, ea, step, bound_reg, bound_imm, cc })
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
/// pointer up, every byte the pass reads before it writes it has to be as it
/// was: Tiger Woods calls one small function twice in a row, where the
/// registers are the same and only the return address, which `ret` reads,
/// differs. The thread is held at the start, where nothing is changed, so
/// whatever runs meanwhile sees the stack as it can be there.
///
/// A byte of the stack's window the pass writes before it reads it may be
/// left otherwise ([`Walk::dead`]): no pass reads what was there, and the
/// thread, held, leaves it as the last pass wrote it, as when it is stopped
/// for a while after that pass. Halo 2 keeps the time-stamp counter's last
/// reading so, in its caller's frame.
///
/// What is in the way otherwise is the error. It decides nothing: it is
/// counted (`SpinCensus`).
#[cfg(test)]
pub(crate) fn prove_wait_loop(regs: &Regs, env: &Env) -> Result<Proof, Miss> {
    prove_wait_loop_for(regs, env, true)
}

pub(crate) fn prove_wait_loop_for(
    regs: &Regs,
    env: &Env,
    record_path: bool,
) -> Result<Proof, Miss> {
    prove_wait_loop_inner(regs, env, record_path, true)
}

struct FixedClock<'a> {
    inner: &'a dyn KernelView,
    clock: Clock,
    reading: u64,
}

impl KernelView for FixedClock<'_> {
    fn object(&self, handle: u32) -> u32 {
        self.inner.object(handle)
    }
    fn ethread(&self) -> u32 {
        self.inner.ethread()
    }
    fn waited(&self, object: u32) -> bool {
        self.inner.waited(object)
    }
    fn outranked(&self) -> bool {
        self.inner.outranked()
    }
    fn apc_pending(&self) -> bool {
        self.inner.apc_pending()
    }
    fn perf_counter(&self) -> u64 {
        if self.clock == Clock::Perf { self.reading } else { self.inner.perf_counter() }
    }
    fn tsc(&self) -> Option<u64> {
        if self.clock == Clock::Tsc { Some(self.reading) } else { self.inner.tsc() }
    }
    fn device_read(&self, pa: u32, size: u8) -> Option<u32> {
        self.inner.device_read(pa, size)
    }
    fn device_write(
        &self,
        pa: u32,
        size: u8,
        value: u32,
        state: &dyn Fn(u64) -> Option<u64>,
    ) -> Option<Vec<(u64, u64)>> {
        self.inner.device_write(pa, size, value, state)
    }
    fn device_state(&self, key: u64) -> u64 {
        self.inner.device_state(key)
    }
}

fn probe_monotonic_writes(regs: &Regs, env: &Env, proof: &Proof, t_clock: u64, t_mem: u64) -> bool {
    let overrides: Vec<(u32, [u8; 4])> = proof
        .clock_writes
        .iter()
        .filter(|&&(_, _, rbw)| rbw)
        .map(|&(a, l, _)| (a, l.eval(t_mem).to_le_bytes()))
        .collect();
    let read = |va: u32, buf: &mut [u8]| -> bool {
        if !(env.read)(va, buf) {
            return false;
        }
        for &(a, bytes) in &overrides {
            for (i, &byte) in bytes.iter().enumerate() {
                let target = a.wrapping_add(i as u32);
                let off = target.wrapping_sub(va) as usize;
                if off < buf.len() {
                    buf[off] = byte;
                }
            }
        }
        true
    };
    let kernel = FixedClock { inner: env.kernel, clock: proof.clock, reading: t_clock };
    let probe_env = Env { read: &read, trap: env.trap, alone: env.alone, kernel: &kernel };
    let Ok(p2) = prove_wait_loop_inner(regs, &probe_env, false, false) else {
        return false;
    };
    let writes_ok = if t_mem == t_clock {
        p2.clock_writes.is_empty()
    } else {
        p2.clock_writes == proof.clock_writes
    };
    p2.until == proof.until
        && p2.clock == proof.clock
        && writes_ok
        && p2.device_reads == proof.device_reads
        && p2.device_state == proof.device_state
}

fn prove_wait_loop_inner(
    regs: &Regs,
    env: &Env,
    record_path: bool,
    verify_monotonic: bool,
) -> Result<Proof, Miss> {
    let mut w = Walk::new(regs, env);
    let mut came_back = false;
    let mut before = regs.eip;
    for _ in 0..MAX_STEPS {
        let at = w.eip;
        w.insn = at;
        if record_path {
            w.path.push(at);
        }
        if let Err(why) = w.step() {
            // What stopped the walk, also with a store not undone yet: the
            // rest of the pass might undo it.
            let at = match why {
                Why::Kernel(_) => before,
                Why::Store => w.changed_outside().unwrap_or(at),
                _ => at,
            };
            return Err(Miss { why, at });
        }
        before = at;
        if w.eip == regs.eip {
            // The loop's end: the registers and the stack as at the start
            // (a routine the loop calls twice comes back to the same
            // instruction half way, with another return address). Memory
            // outside the stack and devices have to be as they were too.
            if w.registers_and_stack_as_at_the_start(regs)
                && let Some(at) = w.changed_outside()
            {
                return Err(Miss { why: Why::Store, at });
            }
            if w.is_as_at_the_start(regs) && w.time_left_nowhere(regs) {
                if w.used.get() & 1 << FLAGS_BIT != 0 {
                    // The flags are compared with the start's: as they are
                    // for the whole time.
                    w.read_flags(FLAGS);
                }
                let miss = Miss { why: Why::Changing, at: regs.eip };
                let mut read = w.take_read().ok_or(miss)?;
                let clock_writes = w.collect_clock_writes();
                // What was in a byte the pass writes first (or a verified
                // monotonic clock cache) makes no difference to exact byte equality.
                for e in &mut read {
                    if w.dead(e.0) || clock_writes.iter().any(|&(a, _, _)| e.0.wrapping_sub(a) < 4)
                    {
                        e.1 = None;
                    }
                }
                let proof = Proof {
                    regs: *regs,
                    read,
                    yields: w.yields,
                    handles: w.handles,
                    releases: w.releases,
                    alertable: w.alertable,
                    until: w.clock.map(|_| w.until.get()),
                    clock: w.clock_kind,
                    path: if record_path {
                        let mut p = w.path;
                        p.sort_unstable();
                        p.dedup();
                        p
                    } else {
                        Vec::new()
                    },
                    device_reads: w.device_reads.take(),
                    device_state: w.device.iter().map(|&(k, was, _, _)| (k, was)).collect(),
                    code: std::mem::take(&mut w.code_lines),
                    clock_writes,
                };
                if verify_monotonic && proof.clock_writes.iter().any(|&(_, _, rbw)| rbw) {
                    let (Some(t0), Some(until)) = (w.clock, proof.until) else {
                        return Err(Miss { why: Why::Store, at: regs.eip });
                    };
                    if until <= t0
                        || !probe_monotonic_writes(regs, env, &proof, until, t0)
                        || !probe_monotonic_writes(regs, env, &proof, until, until)
                    {
                        return Err(Miss { why: Why::Store, at: regs.eip });
                    }
                }
                // RAM is read a line at a time and once: what it read has to
                // be there still (a device, or another thread of the host,
                // may have written it meanwhile).
                return if proof.holds(regs, env) { Ok(proof) } else { Err(miss) };
            }
            came_back = true;
        }
    }
    let miss = Miss { why: if came_back { Why::Moved } else { Why::Long }, at: regs.eip };
    Err(w.store_first(miss))
}

/// An operand a ModRM byte names.
#[derive(Clone, Copy, PartialEq, Eq)]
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
    /// The instructions walked.
    path: Vec<u32>,
    /// Lines of code the walk ran, as they were ([`Walk::code_byte`]); and
    /// whether it stored in one of them.
    code_lines: Vec<(u32, [u8; LINE as usize])>,
    code_at: usize,
    cur_code_line: u32,
    cur_code: [u8; LINE as usize],
    cur_code_fast: bool,
    code_touched: bool,
    /// Lines of RAM read, by address, [`LINES`] of them ([`Walk::byte`]):
    /// `(line_addr, recorded_read_mask, bytes)`.
    lines: RefCell<[(u32, u64, [u8; LINE as usize]); LINES]>,
    lines_valid: Cell<u64>,
    /// Device registers read ([`KernelView::device_read`]), and the device
    /// state written: key, at the start, now, and the instruction that first
    /// changed it.
    device_reads: RefCell<Vec<(u32, u8, u32)>>,
    device: Vec<(u64, u64, u64, u32)>,
    outside: Vec<(u32, u32)>,
    outside_changed: usize,
    /// The clock the walk read, once for the whole walk: the pass is taken
    /// to happen at one time. Which clock that is: one only.
    clock: Option<u64>,
    clock_kind: Clock,
    /// The registers and the doublewords of memory (by address) that hold a
    /// value the clock gave ([`Lin`]).
    lin: [Option<Lin>; 8],
    mem_lin: Vec<(u32, Lin)>,
    /// The instruction read such a value; and it follows time through it.
    timed: Cell<bool>,
    follows_time: bool,
    /// The last reading of the clock for which the walk is what it was: each
    /// instruction that used the clock's value keeps it to the readings for
    /// which its result and flags are the same ([`Walk::keep`]).
    until: Cell<u64>,
    /// Flags an instruction using the clock's value set, each with what
    /// keeps it as it is ([`Walk::keep`]): applied when it is read, dropped
    /// when it is set again.
    flag_keeps: RefCell<Vec<(u32, Lin, i128, i128)>>,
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
    /// Bytes of the stack's window from `top` up that a load read before
    /// the walk wrote them ([`Walk::dead`]).
    loaded: RefCell<Vec<u32>>,
    /// The bytes stored below `top`, indexed by `at - (top - STACK_ROOM)`.
    below: [u8; STACK_ROOM as usize],
    /// Presence bitmap for [`Self::below`].
    below_set: [u64; (STACK_ROOM / 64) as usize],
    /// Whether the pass evaluated at least one conditional test (`jcc`/`cmov`/`setcc`).
    has_cond: Cell<bool>,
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
            path: Vec::new(),
            device_reads: RefCell::default(),
            device: Vec::new(),
            lines: RefCell::new([(u32::MAX, 0, [0; LINE as usize]); LINES]),
            lines_valid: Cell::new(0),
            code_lines: Vec::new(),
            code_at: 0,
            cur_code_line: u32::MAX,
            cur_code: [0; LINE as usize],
            cur_code_fast: false,
            code_touched: false,
            outside: Vec::new(),
            outside_changed: 0,
            clock: None,
            clock_kind: Clock::Perf,
            lin: [None; 8],
            mem_lin: Vec::new(),
            timed: Cell::new(false),
            follows_time: false,
            until: Cell::new(u64::MAX),
            flag_keeps: RefCell::default(),
            used: Cell::new(0),
            replaced: 0,
            env,
            top: regs.gpr[reg::ESP],
            read: RefCell::default(),
            loaded: RefCell::default(),
            below: [0; STACK_ROOM as usize],
            below_set: [0; (STACK_ROOM / 64) as usize],
            has_cond: Cell::new(false),
            above: Vec::new(),
        }
    }

    /// Classifies a 4-byte clock-derived cell `(a, l)` outside the stack window:
    /// returns `Some(read_before_write)` if allowed (`false` = write-only, `true` =
    /// monotonic last-reading cache needing inductive verification).
    fn clock_write_kind(&self, a: u32, l: Lin) -> Option<bool> {
        let t0 = self.clock?;
        if self.code_touched
            || !self.has_cond.get()
            || self.is_below(a)
            || self.is_above(a)
            || l.a == 0
            || !l.is_known()
        {
            return None;
        }
        let mut orig = [0u8; 4];
        for (i, slot) in orig.iter_mut().enumerate() {
            let b = a.wrapping_add(i as u32);
            let k = self.above.binary_search_by_key(&b, |e| e.0).ok()?;
            *slot = self.above[k].1;
        }
        let loaded = self.loaded.borrow();
        let rbw = (0..4).any(|i| loaded.contains(&a.wrapping_add(i)));
        if rbw {
            if l.a <= 0 || l.d != 1 || u32::from_le_bytes(orig) > l.eval(t0) {
                return None;
            }
            Some(true)
        } else {
            Some(false)
        }
    }

    /// Whether `at` belongs to a 32-bit clock-derived store outside the stack
    /// window whose value can be materialized on wait wakeup.
    fn is_clock_write_byte(&self, at: u32) -> bool {
        self.mem_lin
            .iter()
            .any(|&(a, l)| at.wrapping_sub(a) < 4 && self.clock_write_kind(a, l).is_some())
    }

    /// All 32-bit clock-derived stores outside the stack window that changed
    /// RAM during the pass, for materialization on wait wakeup.
    fn collect_clock_writes(&self) -> Vec<(u32, Lin, bool)> {
        self.mem_lin
            .iter()
            .filter_map(|&(a, l)| {
                let rbw = self.clock_write_kind(a, l)?;
                let changed = (0..4).any(|i| {
                    let b = a.wrapping_add(i);
                    self.above
                        .binary_search_by_key(&b, |e| e.0)
                        .is_ok_and(|k| self.above[k].1 != self.above[k].2)
                });
                changed.then_some((a, l, rbw))
            })
            .collect()
    }

    /// No value the clock gave is left where the walk compares it with the
    /// start: in a register it used or in memory over the stack pointer. It
    /// would not be the same at another reading.
    fn time_left_nowhere(&self, regs: &Regs) -> bool {
        // A value that is as at the start now is kept so: until the clock
        // changes it (a timer that keeps the last reading in a variable
        // stores the same value until its next millisecond).
        let used = |i: usize| self.used.get() & 1 << i != 0;
        let t0 = self.clock.unwrap_or(0);
        for i in 0..8 {
            match self.lin[i] {
                Some(l) if i == reg::ESP || used(i) => {
                    if !l.is_known() {
                        return false;
                    }
                    let v = i128::from(regs.gpr[i]);
                    debug_assert_eq!(l.at(t0), v);
                    self.keep(l, v, v);
                }
                _ => {}
            }
        }
        for &(a, l) in &self.mem_lin {
            if self.is_below(a)
                || (0..4).all(|i| self.dead(a.wrapping_add(i)))
                || (0..4).all(|i| self.is_clock_write_byte(a.wrapping_add(i)))
            {
                continue;
            }
            if !l.is_known() {
                return false;
            }
            let v = l.at(t0);
            self.keep(l, v, v);
        }
        true
    }

    /// The instruction that first changed a byte outside the stack's window,
    /// or a device's state, that is not as it was at the start.
    fn changed_outside(&self) -> Option<u32> {
        let device = self.device.iter().find(|d| d.1 != d.2).map(|d| d.3);
        device.or_else(|| {
            self.outside.iter().find_map(|&(at, insn)| {
                let i = self.above.binary_search_by_key(&at, |e| e.0).ok()?;
                (self.above[i].1 != self.above[i].2 && !self.is_clock_write_byte(at))
                    .then_some(insn)
            })
        })
    }

    /// A device's state at `key` as the walk set it, if it did.
    fn device_set(&self, key: u64) -> Option<u64> {
        self.device.iter().find(|d| d.0 == key).map(|d| d.2)
    }

    /// A store to a device register: the state it sets, if the device says
    /// that is all it does; it has to be as it was by the first time back,
    /// as memory outside the stack has to.
    fn device_store(&mut self, a: u32, bytes: u32, v: u32) -> Result<(), Why> {
        let state = |k: u64| self.device_set(k);
        let sets = self.env.kernel.device_write(a, bytes as u8, v, &state).ok_or(Why::Device(a))?;
        for (key, value) in sets {
            match self.device.iter_mut().find(|d| d.0 == key) {
                Some(d) => d.2 = value,
                None => {
                    let was = self.env.kernel.device_state(key);
                    self.device.push((key, was, value, self.insn));
                }
            }
        }
        Ok(())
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
        self.registers_and_stack_as_at_the_start(regs)
            && self
                .above
                .iter()
                .all(|&(at, was, is)| was == is || self.dead(at) || self.is_clock_write_byte(at))
            && self.device.iter().all(|d| d.1 == d.2)
    }

    /// A byte of the stack's window from the pointer up that the walk wrote
    /// before anything read it: what was there at the start makes no
    /// difference to the pass ([`prove_wait_loop`]).
    fn dead(&self, at: u32) -> bool {
        self.is_above(at) && !self.loaded.borrow().contains(&at)
    }

    /// [`Walk::is_as_at_the_start`] for the registers, the flags and the
    /// stack's window alone.
    fn registers_and_stack_as_at_the_start(&self, regs: &Regs) -> bool {
        let used = |bit: usize| self.used.get() & 1 << bit != 0;
        (0..8).all(|i| self.r[i] == regs.gpr[i] || (i != reg::ESP && !used(i)))
            && (!used(FLAGS_BIT) || ((self.fl ^ regs.eflags) | self.undef) & FLAGS == 0)
            && self
                .above
                .iter()
                .all(|&(at, was, is)| was == is || !self.is_above(at) || self.dead(at))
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
        if !self.flag_keeps.borrow().is_empty() {
            let keeps = self.flag_keeps.take();
            let (now, later): (Vec<_>, Vec<_>) = keeps.into_iter().partition(|k| k.0 & flags != 0);
            self.flag_keeps.replace(later);
            for (_, l, lo, hi) in now {
                self.keep(l, lo, hi);
            }
        }
    }

    /// All flags get new values, but for `undef`, which have none.
    fn new_flags(&mut self, fl: u32, undef: u32) {
        self.note_replace(FLAGS_BIT);
        self.flag_keeps.get_mut().clear();
        self.fl = (self.fl & !FLAGS) | fl;
        self.undef = undef;
    }

    /// Some flags (`of`) get new values, but for `undef` (of them), which
    /// have none. The others stay.
    fn change_flags(&mut self, of: u32, fl: u32, undef: u32) {
        self.note_use(FLAGS_BIT);
        self.flag_keeps.get_mut().retain(|k| k.0 & of == 0);
        self.fl = (self.fl & !of) | fl;
        self.undef = (self.undef & !of) | undef;
    }

    /// A register (or the flags) gets a value that has nothing of its own.
    fn note_replace(&mut self, bit: usize) {
        self.replaced |= 1 << bit & !self.used.get();
    }

    fn rd(&self, i: usize) -> u32 {
        self.note_use(i);
        if self.lin[i].is_some() {
            self.timed.set(true);
        }
        self.r[i]
    }

    fn wr(&mut self, i: usize, v: u32) {
        self.note_replace(i);
        self.r[i] = v;
        self.lin[i] = None;
    }

    /// The clock's value in memory, as a whole doubleword at `a` (`None`
    /// for anything else there; a part of one is an error).
    fn mem_lin_at(&self, a: u32, bytes: u32) -> Result<Option<Lin>, Why> {
        for &(at, l) in &self.mem_lin {
            if at == a && bytes == 4 {
                return Ok(Some(l));
            }
            if a.wrapping_sub(at) < 4 || at.wrapping_sub(a) < bytes {
                return Err(Why::Time(0)); // a part of one
            }
        }
        Ok(None)
    }

    /// A stepped value of the clock (a quotient, `d` over 1) in `at` becomes
    /// a constant: the walk holds only until its next step.
    fn freeze(&mut self, at: Rm) {
        let l = match at {
            Rm::Reg(i) => self.lin[i],
            Rm::Mem(a) => self.mem_lin.iter().find(|e| e.0 == a).map(|e| e.1),
        };
        let Some(l) = l.filter(|l| l.d > 1) else { return };
        let v = l.at(self.clock.unwrap_or(0));
        self.keep(l, v, v);
        match at {
            Rm::Reg(i) => self.lin[i] = None,
            Rm::Mem(a) => self.mem_lin.retain(|e| e.0 != a),
        }
    }

    /// The clock's value in a 32-bit operand, if it holds one.
    fn lin_of(&self, rm: Rm) -> Result<Option<Lin>, Why> {
        match rm {
            Rm::Reg(i) => Ok(self.lin[i]),
            Rm::Mem(a) => self.mem_lin_at(a, 4),
        }
    }

    /// The instruction moved `l` (the clock's value, or none) to `to`, a
    /// 32-bit operand: it follows time.
    ///
    /// A reading stored outside the stack's window is allowed when the cell is
    /// write-only (never loaded before being written on this pass) and the
    /// value is a known affine function of the clock, so wait wakeup can
    /// materialize the exact value into RAM. Any other changing store outside
    /// the stack ends the walk immediately.
    fn follow_time_checked(&mut self, to: Rm, l: Option<Lin>) -> Result<(), Why> {
        if let (Rm::Mem(a), Some(l)) = (to, l)
            && l.a != 0
            && !self.is_below(a)
            && !self.is_above(a)
        {
            let write_only = l.is_known() && {
                let loaded = self.loaded.borrow();
                (0..4).all(|i| !loaded.contains(&a.wrapping_add(i)))
            };
            let monotonic_candidate = l.a > 0 && l.d == 1;
            if !write_only
                && !monotonic_candidate
                && (0..4).any(|i| {
                    let at = a.wrapping_add(i);
                    self.above
                        .binary_search_by_key(&at, |e| e.0)
                        .is_ok_and(|k| self.above[k].1 != self.above[k].2)
                })
            {
                return Err(Why::Store);
            }
        }
        self.follow_time(to, l);
        Ok(())
    }

    /// See [`Walk::follow_time_checked`].
    fn follow_time(&mut self, to: Rm, l: Option<Lin>) {
        match to {
            Rm::Reg(i) => self.lin[i] = l,
            Rm::Mem(a) => self.set_mem_lin(a, 4, l),
        }
        self.follows_time = true;
    }

    /// The walk holds only while `l` stays in `[lo, hi]`, where it is now.
    fn keep(&self, l: Lin, lo: i128, hi: i128) {
        let t0 = self.clock.unwrap_or(0);
        debug_assert!((lo..=hi).contains(&l.at(t0)), "{l:?} at {t0} outside {lo}..={hi}");
        if let Some(last) = l.last_within(t0, lo, hi) {
            self.until.set(self.until.get().min(last));
        }
    }

    /// Flag `flag`, set from the clock's value, is as it is while `l` stays
    /// in `[lo, hi]`: kept so if it is read.
    fn keep_flag(&self, flag: u32, l: Lin, lo: i128, hi: i128) {
        if l.a != 0 {
            self.flag_keeps.borrow_mut().push((flag, l, lo, hi));
        }
    }

    /// The range of 32-bit values with the sign `v` has: 0..2^31 or
    /// 2^31..2^32.
    fn sign_range(v: i128) -> (i128, i128) {
        if v >= TWO_31 { (TWO_31, TWO_32 - 1) } else { (0, TWO_31 - 1) }
    }

    /// AND, OR or XOR (`kind` 4, 1, 6) of the clock's value with a constant
    /// that keeps it or turns all its bits: AND with all ones, OR with 0,
    /// XOR with 0 or all ones (CDQ's sign in an absolute value). The value
    /// and whether it is turned.
    fn logic_identity(
        kind: usize,
        x: (u32, Option<Lin>),
        y: (u32, Option<Lin>),
    ) -> Option<(Lin, bool)> {
        let (l, c) = match (x.1, y.1) {
            (Some(l), None) => (l, y.0),
            (None, Some(l)) => (l, x.0),
            _ => return None,
        };
        if !l.is_known() {
            return None;
        }
        match (kind, c) {
            (4, u32::MAX) | (1 | 6, 0) => Some((l, false)),
            (6, u32::MAX) => Some((l, true)),
            _ => None,
        }
    }

    /// [`Walk::logic_identity`]'s operation: the flags as `alu` sets them,
    /// ZF and SF kept so (CF and OF are 0, PF undefined). The result, and the
    /// clock's value it is.
    fn logic_time(
        &mut self,
        kind: usize,
        x: (u32, Option<Lin>),
        y: (u32, Option<Lin>),
        l: Lin,
        not: bool,
    ) -> (u32, Option<Lin>) {
        let v = self.alu(kind, x.0, y.0, 32);
        let r = if not { l.neg().plus(TWO_32 - 1) } else { l };
        let t0 = self.clock.unwrap_or(0);
        debug_assert_eq!(r.at(t0), i128::from(v));
        let r0 = r.at(t0);
        if r0 == 0 {
            self.keep_flag(ZF, r, 0, 0);
        } else {
            self.keep_flag(ZF, r, 1, TWO_32 - 1);
        }
        let (slo, shi) = Self::sign_range(r0);
        self.keep_flag(SF, r, slo, shi);
        self.undef |= PF;
        (v, Some(r))
    }

    /// ADD, ADC, SUB, SBB and CMP (`kind` as [`Walk::alu`]) of 32-bit
    /// operands one or both of which the clock gave: the flags as `alu` sets
    /// them, kept so for the readings the walk holds for (the carry, the
    /// result's sign and whether it is zero, and the operands' signs for the
    /// overflow). PF and AF change with every reading: they are undefined.
    /// The result, and the clock's value it is.
    fn alu_time(
        &mut self,
        kind: usize,
        x: (u32, Option<Lin>),
        y: (u32, Option<Lin>),
    ) -> (u32, Option<Lin>) {
        let c = if matches!(kind, 2 | 3) { i128::from(self.fl & CF) } else { 0 };
        let v = self.alu(kind, x.0, y.0, 32);
        let t0 = self.clock.unwrap_or(0);
        let sub = matches!(kind, 3 | 5 | 7);
        let (cx, cy) = (i128::from(x.0), i128::from(y.0));
        let exact = match (x.1, y.1) {
            (Some(a), Some(b)) => {
                if sub {
                    a.sub(b).plus(-c)
                } else {
                    a.add(b).plus(c)
                }
            }
            (Some(a), None) => {
                if sub {
                    a.plus(-cy - c)
                } else {
                    a.plus(cy + c)
                }
            }
            (None, Some(b)) => {
                if sub {
                    b.neg().plus(cx - c)
                } else {
                    b.plus(cx + c)
                }
            }
            (None, None) => Lin::constant(if sub { cx - cy - c } else { cx + cy + c }),
        };
        let e0 = exact.at(t0);
        // The carry: the exact result's side of 0 or 2^32. A result that is
        // kept depends on it; a compare's only through CF.
        let ((lo, hi), r) = if sub {
            if e0 < 0 { ((-TWO_32, -1), exact.plus(TWO_32)) } else { ((0, TWO_32 - 1), exact) }
        } else if e0 >= TWO_32 {
            ((TWO_32, 2 * TWO_32 - 1), exact.plus(-TWO_32))
        } else {
            ((0, TWO_32 - 1), exact)
        };
        if kind != 7 {
            self.keep(exact, lo, hi);
        }
        debug_assert_eq!(r.at(t0), i128::from(v));
        self.keep_flag(CF, exact, lo, hi);
        // Zero or not, and the sign.
        let r0 = r.at(t0);
        if r0 == 0 {
            self.keep_flag(ZF, r, 0, 0);
        } else {
            self.keep_flag(ZF, r, 1, TWO_32 - 1);
        }
        let (slo, shi) = Self::sign_range(r0);
        self.keep_flag(SF, r, slo, shi);
        // The overflow: the operands' signs and the result's.
        for l in [x.1, y.1].into_iter().flatten() {
            let (a, b) = Self::sign_range(l.at(t0));
            self.keep_flag(OF, l, a, b);
        }
        self.keep_flag(OF, r, slo, shi);
        self.undef |= PF;
        (v, (r.a != 0).then_some(r))
    }

    /// Memory at `a` (`bytes` of it) gets a value: the clock's, or none.
    fn set_mem_lin(&mut self, a: u32, bytes: u32, l: Option<Lin>) {
        self.mem_lin.retain(|&(at, _)| a.wrapping_sub(at) >= 4 && at.wrapping_sub(a) >= bytes);
        if let Some(l) = l {
            self.mem_lin.push((a, l));
        }
    }

    /// A byte of RAM as it is (`false` where there is none), through
    /// [`Walk::lines`]: the walk reads thousands, and a read of the
    /// machine's memory translates its address each time.
    fn byte(&self, a: u32, out: &mut u8) -> bool {
        let line = a & !(LINE - 1);
        let slot = ((line / LINE) as usize) & (LINES - 1);
        let bit = 1u64 << slot;
        let mut lines = self.lines.borrow_mut();
        if (self.lines_valid.get() & bit) == 0 || lines[slot].0 != line {
            let mut bytes = [0u8; LINE as usize];
            if !(self.env.read)(line, &mut bytes) {
                // Not RAM whole: byte by byte, without a line.
                drop(lines);
                let mut b = [0u8];
                let ok = (self.env.read)(a, &mut b);
                *out = b[0];
                return ok;
            }
            // A line read again may have changed meanwhile: the proof is
            // checked against memory once made ([`prove_wait_loop`]).
            lines[slot] = (line, 0, bytes);
            self.lines_valid.set(self.lines_valid.get() | bit);
        }
        *out = lines[slot].2[(a - line) as usize];
        true
    }

    /// A byte of RAM whose value the walk uses.
    fn ram_load(&self, a: u32) -> Result<u8, Why> {
        let line = a & !(LINE - 1);
        let off = (a - line) as usize;
        let slot = ((line / LINE) as usize) & (LINES - 1);
        let slot_bit = 1u64 << slot;
        let byte_bit = 1u64 << off;
        let mut lines = self.lines.borrow_mut();
        if (self.lines_valid.get() & slot_bit) == 0 || lines[slot].0 != line {
            let mut bytes = [0u8; LINE as usize];
            if !(self.env.read)(line, &mut bytes) {
                drop(lines);
                let mut b = [0u8];
                (self.env.read)(a, &mut b).then_some(()).ok_or(not_ram(a))?;
                self.read.borrow_mut().push((a, Some(b[0])));
                self.loaded.borrow_mut().push(a);
                return Ok(b[0]);
            }
            lines[slot] = (line, byte_bit, bytes);
            self.lines_valid.set(self.lines_valid.get() | slot_bit);
            let b = bytes[off];
            self.read.borrow_mut().push((a, Some(b)));
            self.loaded.borrow_mut().push(a);
            return Ok(b);
        }
        let b = lines[slot].2[off];
        if (lines[slot].1 & byte_bit) == 0 {
            lines[slot].1 |= byte_bit;
            self.read.borrow_mut().push((a, Some(b)));
            self.loaded.borrow_mut().push(a);
        }
        Ok(b)
    }

    fn ram(&self, a: u32) -> Result<u8, Why> {
        let line = a & !(LINE - 1);
        let off = (a - line) as usize;
        let slot = ((line / LINE) as usize) & (LINES - 1);
        let slot_bit = 1u64 << slot;
        let byte_bit = 1u64 << off;
        let mut lines = self.lines.borrow_mut();
        if (self.lines_valid.get() & slot_bit) == 0 || lines[slot].0 != line {
            let mut bytes = [0u8; LINE as usize];
            if !(self.env.read)(line, &mut bytes) {
                drop(lines);
                let mut b = [0u8];
                (self.env.read)(a, &mut b).then_some(()).ok_or(not_ram(a))?;
                self.read.borrow_mut().push((a, Some(b[0])));
                return Ok(b[0]);
            }
            lines[slot] = (line, byte_bit, bytes);
            self.lines_valid.set(self.lines_valid.get() | slot_bit);
            let b = bytes[off];
            self.read.borrow_mut().push((a, Some(b)));
            return Ok(b);
        }
        let b = lines[slot].2[off];
        if (lines[slot].1 & byte_bit) == 0 {
            lines[slot].1 |= byte_bit;
            self.read.borrow_mut().push((a, Some(b)));
        }
        Ok(b)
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

    #[inline(always)]
    fn fetch8(&mut self) -> Result<u8, Why> {
        let eip = self.eip;
        if !self.code_touched && self.cur_code_fast && (eip & !(LINE - 1)) == self.cur_code_line {
            self.eip = eip.wrapping_add(1);
            return Ok(self.cur_code[(eip & (LINE - 1)) as usize]);
        }
        self.fetch8_slow()
    }

    #[cold]
    fn fetch8_slow(&mut self) -> Result<u8, Why> {
        if self.eip.wrapping_sub(self.env.trap.0) < self.env.trap.1.wrapping_sub(self.env.trap.0) {
            return Err(Why::Kernel(self.eip.wrapping_sub(self.env.trap.0)));
        }
        // Code is read from RAM, so it may not be what the walk stored.
        let changed = |at| self.above.binary_search_by_key(&at, |e| e.0).is_ok();
        if self.is_below(self.eip) || (self.code_touched && changed(self.eip)) {
            return Err(Why::Stale);
        }
        let b = self.code_byte(self.eip)?;
        self.eip = self.eip.wrapping_add(1);
        Ok(b)
    }

    /// A byte of code: from the lines of code the walk read, a line at once
    /// (the proof keeps each whole line, [`Proof::holds`]). Code in memory
    /// that is not RAM a whole line at a time is read as data is.
    fn code_byte(&mut self, a: u32) -> Result<u8, Why> {
        let line = a & !(LINE - 1);
        let at = (a - line) as usize;
        let trap0 = self.env.trap.0;
        let trap_len = self.env.trap.1.wrapping_sub(trap0);
        let below_lo = self.top.wrapping_sub(STACK_ROOM);
        let can_fast = !(line.wrapping_sub(trap0) < trap_len
            || trap0.wrapping_sub(line) < LINE
            || line.wrapping_sub(below_lo) < STACK_ROOM
            || below_lo.wrapping_sub(line) < LINE);
        if let Some(l) = self.code_lines.get(self.code_at).filter(|l| l.0 == line) {
            self.cur_code_line = line;
            self.cur_code = l.1;
            self.cur_code_fast = can_fast;
            return Ok(l.1[at]);
        }
        if let Some(i) = self.code_lines.iter().position(|l| l.0 == line) {
            self.code_at = i;
            let bytes = self.code_lines[i].1;
            self.cur_code_line = line;
            self.cur_code = bytes;
            self.cur_code_fast = can_fast;
            return Ok(bytes[at]);
        }
        let mut bytes = [0u8; LINE as usize];
        if !(self.env.read)(line, &mut bytes) {
            return self.ram(a);
        }
        // The walk stored in this line before it ran it: each byte of code
        // fetched is looked up among the stores from now on.
        let k = self.above.partition_point(|e| e.0 < line);
        if self.above.get(k).is_some_and(|e| e.0.wrapping_sub(line) < LINE) {
            self.code_touched = true;
        }
        self.code_at = self.code_lines.len();
        self.code_lines.push((line, bytes));
        self.cur_code_line = line;
        self.cur_code = bytes;
        self.cur_code_fast = can_fast;
        Ok(bytes[at])
    }

    #[inline(always)]
    fn fetch32(&mut self) -> Result<u32, Why> {
        let eip = self.eip;
        let off = (eip & (LINE - 1)) as usize;
        if !self.code_touched
            && self.cur_code_fast
            && (eip & !(LINE - 1)) == self.cur_code_line
            && off <= (LINE as usize) - 4
        {
            self.eip = eip.wrapping_add(4);
            let c = &self.cur_code;
            return Ok(u32::from_le_bytes([c[off], c[off + 1], c[off + 2], c[off + 3]]));
        }
        let mut v = 0u32;
        for i in 0..4 {
            v |= u32::from(self.fetch8()?) << (8 * i);
        }
        Ok(v)
    }

    #[inline(always)]
    fn fetch16(&mut self) -> Result<u32, Why> {
        let eip = self.eip;
        let off = (eip & (LINE - 1)) as usize;
        if !self.code_touched
            && self.cur_code_fast
            && (eip & !(LINE - 1)) == self.cur_code_line
            && off <= (LINE as usize) - 2
        {
            self.eip = eip.wrapping_add(2);
            let c = &self.cur_code;
            return Ok(u32::from(u16::from_le_bytes([c[off], c[off + 1]])));
        }
        Ok(u32::from(self.fetch8()?) | u32::from(self.fetch8()?) << 8)
    }

    /// An 8-bit displacement or immediate, sign-extended.
    fn fetch8s(&mut self) -> Result<u32, Why> {
        Ok(self.fetch8()? as i8 as u32)
    }

    fn load(&self, a: u32, bytes: u32) -> Result<u32, Why> {
        if a >= DEVICES {
            // The device window is mapped one to one (`Kernel::map_device`).
            let v = self.env.kernel.device_read(a, bytes as u8).ok_or(Why::Device(a))?;
            let mut reads = self.device_reads.borrow_mut();
            if !reads.contains(&(a, bytes as u8, v)) {
                reads.push((a, bytes as u8, v));
            }
            return Ok(v);
        }
        if !self.mem_lin.is_empty() && self.mem_lin_at(a, bytes)?.is_some() {
            self.timed.set(true);
        }
        if bytes == 4 {
            let below_lo = self.top.wrapping_sub(STACK_ROOM);
            let idx = a.wrapping_sub(below_lo);
            if idx <= STACK_ROOM - 4 {
                let idx = idx as usize;
                let bit = idx & 63;
                if bit <= 60 {
                    if ((self.below_set[idx >> 6] >> bit) & 0xF) != 0xF {
                        return Err(Why::Stale);
                    }
                    return Ok(u32::from_le_bytes([
                        self.below[idx],
                        self.below[idx + 1],
                        self.below[idx + 2],
                        self.below[idx + 3],
                    ]));
                }
            } else if self.above.is_empty()
                && !self.is_below(a)
                && !self.is_below(a.wrapping_add(3))
                && !self.is_above(a)
                && !self.is_above(a.wrapping_add(3))
                && (a & (LINE - 1)) <= LINE - 4
            {
                let line = a & !(LINE - 1);
                let off = (a - line) as usize;
                let slot = ((line / LINE) as usize) & (LINES - 1);
                let slot_bit = 1u64 << slot;
                let mask4 = 0xFu64 << off;
                let mut lines = self.lines.borrow_mut();
                if (self.lines_valid.get() & slot_bit) != 0 && lines[slot].0 == line {
                    let b = &lines[slot].2;
                    let b4 = [b[off], b[off + 1], b[off + 2], b[off + 3]];
                    let v = u32::from_le_bytes(b4);
                    let unseen = mask4 & !lines[slot].1;
                    if unseen != 0 {
                        lines[slot].1 |= mask4;
                        let mut rd = self.read.borrow_mut();
                        let mut ld = self.loaded.borrow_mut();
                        for (i, &byte) in b4.iter().enumerate() {
                            if (unseen & (1u64 << (off + i))) != 0 {
                                let at = a.wrapping_add(i as u32);
                                rd.push((at, Some(byte)));
                                ld.push(at);
                            }
                        }
                    }
                    return Ok(v);
                }
            }
        }
        let mut v = 0u32;
        for i in 0..bytes {
            let at = a.wrapping_add(i);
            let b = if self.is_below(at) {
                let idx = at.wrapping_sub(self.top.wrapping_sub(STACK_ROOM)) as usize;
                if (self.below_set[idx >> 6] & (1u64 << (idx & 63))) == 0 {
                    return Err(Why::Stale);
                }
                self.below[idx]
            } else {
                let stored = if self.above.is_empty() {
                    Err(0)
                } else {
                    self.above.binary_search_by_key(&at, |e| e.0)
                };
                if let Ok(i) = stored { self.above[i].2 } else { self.ram_load(at)? }
            };
            v |= u32::from(b) << (8 * i);
        }
        Ok(v)
    }

    fn store(&mut self, a: u32, bytes: u32, v: u32) -> Result<(), Why> {
        if a >= DEVICES {
            return self.device_store(a, bytes, v);
        }
        if !self.mem_lin.is_empty() {
            self.set_mem_lin(a, bytes, None);
        }
        if bytes == 4 {
            let below_lo = self.top.wrapping_sub(STACK_ROOM);
            let idx = a.wrapping_sub(below_lo);
            if idx <= STACK_ROOM - 4 {
                let idx = idx as usize;
                let bit = idx & 63;
                if bit <= 60 && ((self.below_set[idx >> 6] >> bit) & 0xF) == 0xF {
                    self.below[idx..idx + 4].copy_from_slice(&v.to_le_bytes());
                    return Ok(());
                }
            }
        }
        for i in 0..bytes {
            let at = a.wrapping_add(i);
            let b = (v >> (8 * i)) as u8;
            if self.is_below(at) {
                let idx = at.wrapping_sub(self.top.wrapping_sub(STACK_ROOM)) as usize;
                let word = idx >> 6;
                let bit = 1u64 << (idx & 63);
                if (self.below_set[word] & bit) == 0 {
                    let mut now = [0u8];
                    self.byte(at, &mut now[0]).then_some(()).ok_or(not_ram(at))?;
                    self.read.borrow_mut().push((at, None));
                    self.below_set[word] |= bit;
                }
                self.below[idx] = b;
            } else {
                // Kept also where it stores what is there: a byte of the
                // stack's window the walk wrote is not read from RAM after.
                match self.above.binary_search_by_key(&at, |e| e.0) {
                    Ok(i) => {
                        let was = self.above[i].1;
                        let prev = self.above[i].2;
                        self.above[i].2 = b;
                        if !self.is_above(at) {
                            if prev == was && b != was {
                                self.outside_changed += 1;
                                if self.outside_changed > MAX_OUTSIDE_CHANGED_BYTES {
                                    return Err(Why::Store);
                                }
                            } else if prev != was && b == was {
                                self.outside_changed -= 1;
                            }
                        }
                    }
                    Err(i) => {
                        let mut now = [0u8];
                        self.byte(at, &mut now[0]).then_some(()).ok_or(not_ram(at))?;
                        self.read.borrow_mut().push((at, Some(now[0])));
                        if self.code_lines.iter().any(|l| l.0 == at & !(LINE - 1)) {
                            self.code_touched = true;
                        }
                        self.above.insert(i, (at, now[0], b));
                        if !self.is_above(at) {
                            self.outside.push((at, self.insn));
                            if b != now[0] {
                                self.outside_changed += 1;
                                if self.outside_changed > MAX_OUTSIDE_CHANGED_BYTES {
                                    return Err(Why::Store);
                                }
                            }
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
        let cf_keeps: Vec<_> =
            self.flag_keeps.get_mut().iter().filter(|k| k.0 == CF).copied().collect();
        self.note_use(FLAGS_BIT);
        let v = self.alu(if down { 5 } else { 0 }, v, 1, bits);
        self.fl = (self.fl & !CF) | cf;
        self.undef |= undef;
        self.flag_keeps.get_mut().extend(cf_keeps);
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
    /// MUL and DIV (`kind` 4 and 6) where the clock's value takes part, by
    /// a constant: done as the processor does them, and true. MUL's product
    /// stays the clock's value, its high half a constant while the product
    /// stays between two multiples of 2^32. DIV's quotient is a constant
    /// while the dividend stays between two multiples of the divisor, and
    /// its remainder is the clock's value. False, with nothing done, where
    /// the clock takes no part; an error for any other use of it.
    fn mul_div_time(&mut self, kind: usize, v: u32, vl: Option<Lin>) -> Result<bool, Why> {
        let (xl, el) = (self.lin[reg::EAX], self.lin[reg::EDX]);
        let no = Why::Time(0xF7);
        let t0 = self.clock.unwrap_or(0);
        match kind {
            4 if xl.is_some() || vl.is_some() => {
                let (l, c) = match (xl, vl) {
                    (Some(l), None) if l.is_plain() => (l, v),
                    (None, Some(l)) if l.is_plain() => (l, self.r[reg::EAX]),
                    _ => return Err(no), // a product of two, or of a quotient
                };
                self.rd(reg::EAX);
                let c = i128::from(c);
                let a = i64::try_from(i128::from(l.a) * c).map_err(|_| no)?;
                let p = Lin::linear(a, l.b * c);
                let high = p.at(t0) >> 32;
                self.keep(p, high << 32, ((high + 1) << 32) - 1);
                let low = p.plus(-(high << 32));
                self.mul_flags(high != 0);
                self.wr(reg::EAX, low.at(t0) as u32);
                self.wr(reg::EDX, high as u32);
                self.lin[reg::EAX] = (low.a != 0).then_some(low);
            }
            6 if xl.is_some() || el.is_some() || vl.is_some() => {
                let (Some(l), None, None) = (xl, el, vl) else { return Err(no) };
                if v == 0 || !l.is_known() {
                    return Err(no);
                }
                self.rd(reg::EAX);
                // The dividend, EDX:EAX: EDX a constant here.
                let n = l.plus(i128::from(self.rd(reg::EDX)) << 32);
                // floor(floor(x / d) / c) is floor(x / (d * c)).
                let q = Lin { d: n.d * i128::from(v), ..n };
                let q0 = q.at(t0);
                if q0 >= TWO_32 {
                    return Err(no); // #DE
                }
                self.keep(q, 0, TWO_32 - 1);
                let rem = n.at(t0) - q0 * i128::from(v);
                self.new_flags(0, FLAGS);
                self.wr(reg::EAX, q0 as u32);
                self.wr(reg::EDX, rem as u32);
                self.lin[reg::EAX] = Some(q);
                // The remainder falls back at each step.
                self.lin[reg::EDX] = Some(Lin::unknown());
            }
            _ => return Ok(false),
        }
        self.follows_time = true;
        Ok(true)
    }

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
        self.has_cond.set(true);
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
        if in_trap && ordinal == KE_QUERY_PERFORMANCE_COUNTER {
            let t = self.read_clock(Clock::Perf)?;
            self.eip = self.pop()?;
            self.clock_in_edx_eax(t);
            return Ok(());
        }
        if in_trap && let Some(status) = self.export(ordinal)? {
            // A stdcall: EDX:EAX the status, the return address and the
            // arguments popped.
            let ret = self.pop()?;
            let args = match ordinal {
                NT_RELEASE_MUTANT => 8,
                NT_WAIT_FOR_SINGLE_OBJECT | KE_DELAY_EXECUTION_THREAD => 12,
                _ => 16,
            };
            self.r[reg::ESP] = self.r[reg::ESP].wrapping_add(args);
            self.eip = ret;
            self.wr(reg::EAX, status);
            self.wr(reg::EDX, 0);
            return Ok(());
        }
        self.timed.set(false);
        self.follows_time = false;
        let op = self.peek_op();
        self.instruction()?;
        if self.timed.get() && !self.follows_time {
            return Err(Why::Time(op));
        }
        if self.used_undef.get() { Err(Why::Undefined) } else { Ok(()) }
    }

    /// A reading of `clock`: the walk's one reading, the first time taken
    /// from the kernel. A second clock, or one the kernel cannot say, is no
    /// proof.
    fn read_clock(&mut self, clock: Clock) -> Result<u64, Why> {
        if let Some(t) = self.clock {
            return if self.clock_kind == clock { Ok(t) } else { Err(Why::Clock) };
        }
        let t = reading(self.env.kernel, clock).ok_or(Why::Clock)?;
        self.clock = Some(t);
        self.clock_kind = clock;
        Ok(t)
    }

    /// EDX:EAX the clock's reading `t`, as a value of the clock (`Lin`): EAX
    /// its low half, EDX its high one, the same while the count stays under
    /// the next multiple of 2^32.
    fn clock_in_edx_eax(&mut self, t: u64) {
        let high = t >> 32;
        self.wr(reg::EAX, t as u32);
        self.wr(reg::EDX, high as u32);
        // The high half is a constant while the low one stays in its window.
        let low = Lin::linear(1, -(i128::from(high) << 32));
        self.keep(low, 0, TWO_32 - 1);
        self.lin[reg::EAX] = Some(low);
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
            KE_DELAY_EXECUTION_THREAD => {
                // KeDelayExecutionThread(WaitMode, Alertable, Interval) with
                // an interval of zero (Sleep(0)): `ke.rs` returns at once,
                // having given the rest of the slice to a ready thread. With
                // none ready it does nothing, as a yield ([`Walk::yields`]).
                let (alertable, interval) = (arg(self, 1)?, arg(self, 2)?);
                if interval == 0
                    || !self.env.alone
                    || self.load(interval, 4)? != 0
                    || self.load(interval.wrapping_add(4), 4)? != 0
                {
                    return Err(no);
                }
                if alertable & 0xFF != 0 {
                    if self.env.kernel.apc_pending() {
                        return Err(no);
                    }
                    self.alertable = true;
                }
                self.yields = true;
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

    /// The opcode at `eip`, past a LOCK, FS or operand-size prefix, for a
    /// census reason (`0x0Fxx` for a two-byte one; 0 where there is no RAM).
    fn peek_op(&self) -> u32 {
        let mut b = [0u8; 4];
        if !(self.env.read)(self.eip, &mut b) {
            return 0;
        }
        let mut i = 0;
        while i < 3 && matches!(b[i], 0xF0 | 0x64 | 0x66) {
            i += 1;
        }
        if b[i] == 0x0F && i < 3 { 0x0F00 | u32::from(b[i + 1]) } else { u32::from(b[i]) }
    }

    /// An instruction of the 00h to 3Fh block that the clock's value takes
    /// part in, if the walk follows time through it (32 bits: ADD, ADC, SUB,
    /// SBB and CMP, and XOR or SUB of a register with itself, which is 0
    /// whatever it held): done, and true. False, with nothing done, for
    /// anything else.
    fn alu_follows_time(&mut self, op: u8, bits: u32) -> Result<bool, Why> {
        if bits != 32 || self.lin.iter().all(Option::is_none) && self.mem_lin.is_empty() {
            return Ok(false);
        }
        let (kind, form) = (usize::from(op >> 3), op & 7);
        if form & 1 == 0 {
            return Ok(false); // 8 bits
        }
        let start = self.eip;
        let (x, y, to) = match form {
            1 | 3 => {
                let (regf, rm) = self.modrm()?;
                if matches!(kind, 5 | 6) && rm == Rm::Reg(regf) && self.lin[regf].is_some() {
                    // Zero, whatever it held.
                    let r = self.rd(regf);
                    let v = self.alu(kind, r, r, 32);
                    self.wr(regf, v);
                    self.follow_time(Rm::Reg(regf), None);
                    return Ok(true);
                }
                let r = (self.r[regf], self.lin[regf]);
                let m = match rm {
                    Rm::Reg(i) => (self.r[i], self.lin[i]),
                    Rm::Mem(a) => (self.load(a, 4)?, self.mem_lin_at(a, 4)?),
                };
                let followed = match (r.1, m.1) {
                    (None, None) => false,
                    (Some(a), Some(b)) => a.is_plain() && b.is_plain(),
                    (Some(l), None) | (None, Some(l)) => l.is_known(),
                };
                let logic = Self::logic_identity(kind, r, m);
                if !followed || !(matches!(kind, 0 | 2 | 3 | 5 | 7) || logic.is_some()) {
                    // Stepped values (quotients) it uses are frozen: constants
                    // until their next step. The instruction then runs as
                    // any other.
                    self.freeze(Rm::Reg(regf));
                    self.freeze(rm);
                    self.eip = start;
                    return Ok(false);
                }
                // Used as the walk notes it.
                self.rd(regf);
                if let Rm::Reg(i) = rm {
                    self.rd(i);
                }
                if form == 1 { (m, r, rm) } else { (r, m, Rm::Reg(regf)) }
            }
            _ => {
                if !self.lin[reg::EAX].is_some_and(Lin::is_known)
                    || !matches!(kind, 0 | 2 | 3 | 5 | 7)
                {
                    return Ok(false);
                }
                let b = self.fetch32()?;
                ((self.rd(reg::EAX), self.lin[reg::EAX]), (b, None), Rm::Reg(reg::EAX))
            }
        };
        let (v, l) = match Self::logic_identity(kind, x, y) {
            Some((l, not)) => self.logic_time(kind, x, y, l, not),
            None => self.alu_time(kind, x, y),
        };
        if kind != 7 {
            match to {
                Rm::Reg(i) => self.wr(i, v),
                Rm::Mem(a) => self.store(a, 4, v)?,
            }
            self.follow_time(to, l);
        } else {
            self.follows_time = true;
        }
        Ok(true)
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
            0x00..=0x3F if op & 7 < 6 && self.alu_follows_time(op, bits)? => {}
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
            0x50..=0x57 => {
                let i = usize::from(op & 7);
                let l = self.lin[i];
                self.push(self.rd(i))?;
                self.follow_time(Rm::Mem(self.r[reg::ESP]), l);
            }
            0x58..=0x5F => {
                let l = self.lin_of(Rm::Mem(self.r[reg::ESP]))?;
                let v = self.pop()?;
                self.wr(usize::from(op & 7), v);
                self.follow_time(Rm::Reg(usize::from(op & 7)), l);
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
                let a = self.get(rm, bits)?;
                let l = if op != 0x80 && bits == 32 { self.lin_of(rm)? } else { None };
                if let Some(l) = l.filter(|l| l.is_known()) {
                    // The clock's value and a constant.
                    let (x, y) = ((a, Some(l)), (b, None));
                    let done = match Self::logic_identity(kind, x, y) {
                        Some((l, not)) => Some(self.logic_time(kind, x, y, l, not)),
                        None if matches!(kind, 0 | 2 | 3 | 5 | 7) => {
                            Some(self.alu_time(kind, x, y))
                        }
                        None => None,
                    };
                    if let Some((v, l)) = done {
                        if kind != 7 {
                            self.set(rm, 32, v)?;
                            self.follow_time(rm, l);
                        } else {
                            self.follows_time = true;
                        }
                        return Ok(());
                    }
                }
                let v = self.alu(kind, a, b, bits);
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
                let l = self.lin[regf];
                self.set(rm, bits, self.get_reg(regf, bits))?;
                if bits == 32 {
                    self.follow_time_checked(rm, l)?;
                }
            }
            0x8A | 0x8B => {
                let (regf, rm) = self.modrm()?;
                let v = self.get(rm, bits)?;
                if bits == 32 {
                    let l = self.lin_of(rm)?;
                    self.set_reg(regf, bits, v);
                    self.follow_time(Rm::Reg(regf), l);
                } else {
                    self.set_reg(regf, bits, v);
                }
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
                if let Some(l) = self.lin[reg::EAX].filter(|l| l.is_known()) {
                    // CDQ: EAX's sign, a constant while EAX keeps it.
                    let (lo, hi) = Self::sign_range(l.at(self.clock.unwrap_or(0)));
                    self.keep(l, lo, hi);
                    self.follows_time = true;
                }
                self.wr(reg::EDX, v);
            }
            0xF3 => (self.fetch8()? == 0x90).then_some(()).ok_or(unknown(0))?, // PAUSE
            0xA0 | 0xA1 => {
                let a = self.fetch32()?.wrapping_add(self.seg);
                let l = if bits == 32 { self.mem_lin_at(a, 4)? } else { None };
                let v = self.load(a, bits / 8)?;
                self.set_reg(reg::EAX, bits, v);
                if bits == 32 && l.is_some() {
                    self.follow_time(Rm::Reg(reg::EAX), l);
                }
            }
            0xA2 | 0xA3 => {
                let a = self.fetch32()?.wrapping_add(self.seg);
                let l = if bits == 32 { self.lin[reg::EAX] } else { None };
                self.store(a, bits / 8, self.get_reg(reg::EAX, bits))?;
                if bits == 32 && l.is_some() {
                    self.follow_time_checked(Rm::Mem(a), l)?;
                }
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
                        let l = self.lin_of(rm)?;
                        if !self.mul_div_time(regf, v, l)? {
                            self.mul_div(regf, v).ok_or(unknown(regf))?;
                        }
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
                    0x31 => {
                        // RDTSC: as the counter's call, at the TSC's rate.
                        let t = self.read_clock(Clock::Tsc)?;
                        self.clock_in_edx_eax(t);
                    }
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

/// **A value the clock gave**, exactly: `floor((a * t + b) / d)` for the
/// clock reading `t` (in its own ticks), which the register or memory
/// holding it has modulo 2^32. `d` is 1 but for a quotient (DIV), which
/// steps where the clock passes a multiple of its divisor. `d` 0 marks one
/// the walk cannot say (DIV's remainder, which falls back at each step): any
/// use of it is no proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Lin {
    pub a: i64,
    pub b: i128,
    pub d: i128,
}

impl Lin {
    fn constant(b: i128) -> Self {
        Self { a: 0, b, d: 1 }
    }

    fn linear(a: i64, b: i128) -> Self {
        Self { a, b, d: 1 }
    }

    /// One the walk cannot say.
    fn unknown() -> Self {
        Self { a: 1, b: 0, d: 0 }
    }

    /// `a * t + b` itself (no divisor).
    fn is_plain(self) -> bool {
        self.d == 1
    }

    fn is_known(self) -> bool {
        self.d >= 1
    }

    pub(crate) fn eval(self, t: u64) -> u32 {
        self.at(t) as u32
    }

    fn at(self, t: u64) -> i128 {
        (i128::from(self.a) * i128::from(t) + self.b).div_euclid(self.d.max(1))
    }

    /// The sum of two plain ones.
    fn add(self, o: Self) -> Self {
        Self::linear(self.a + o.a, self.b + o.b)
    }

    /// The difference of two plain ones.
    fn sub(self, o: Self) -> Self {
        Self::linear(self.a - o.a, self.b - o.b)
    }

    fn plus(self, c: i128) -> Self {
        Self { b: self.b + c * self.d, ..self }
    }

    /// Minus it: `-floor(x / d)` is `floor((d - 1 - x) / d)`.
    fn neg(self) -> Self {
        Self { a: -self.a, b: self.d - 1 - self.b, d: self.d }
    }

    /// The last reading of the clock from `t0` on for which the value stays
    /// in `[lo, hi]` (it is there at `t0`); `None` for all of them.
    fn last_within(self, t0: u64, lo: i128, hi: i128) -> Option<u64> {
        let d = self.d.max(1);
        // floor(x / d) in [lo, hi] is x in [lo * d, hi * d + d - 1].
        let (lo, hi) = (lo * d, hi * d + d - 1);
        let (a, b) = (i128::from(self.a), self.b);
        let last = match a.cmp(&0) {
            std::cmp::Ordering::Equal => return None,
            std::cmp::Ordering::Greater => (hi - b).div_euclid(a),
            std::cmp::Ordering::Less => (b - lo).div_euclid(-a),
        };
        Some(u64::try_from(last.max(i128::from(t0))).unwrap_or(u64::MAX))
    }
}

const TWO_32: i128 = 1 << 32;
const TWO_31: i128 = 1 << 31;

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
        let base = w.top.wrapping_sub(STACK_ROOM);
        let below_iter = (0..STACK_ROOM as usize).filter_map(|idx| {
            ((w.below_set[idx >> 6] & (1u64 << (idx & 63))) != 0)
                .then_some((base.wrapping_add(idx as u32), w.below[idx]))
        });
        let stored: Vec<(u32, u8)> = below_iter.chain(w.above.iter().map(|e| (e.0, e.2))).collect();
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
            let mm = m.0.borrow();
            buf.copy_from_slice(&mm[a as usize..a as usize + buf.len()]);
            if (a..a + buf.len() as u32).contains(&DATA) {
                reads.set(reads.get() + 1);
                buf[(DATA - a) as usize] = reads.get();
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
        m.w32(DATA + 8, 0x3_0000 + 127);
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

    /// A kernel whose performance counter reads `0` (and that has no
    /// objects).
    struct Counter(u64);

    impl KernelView for Counter {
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
        fn perf_counter(&self) -> u64 {
            self.0
        }
        fn tsc(&self) -> Option<u64> {
            Some(self.0)
        }
    }

    impl Mem {
        fn walk_at(&self, regs: &Regs, t: u64) -> Result<Proof, Miss> {
            let read = |a: u32, buf: &mut [u8]| {
                let m = self.0.borrow();
                let (a, n) = (a as usize, buf.len());
                if a < 0x1000 || a + n > m.len() {
                    return false;
                }
                buf.copy_from_slice(&m[a..a + n]);
                true
            };
            let env =
                Env { read: &read, trap: (0x3_0000, 0x3_1000), alone: true, kernel: &Counter(t) };
            prove_wait_loop(regs, &env)
        }
    }

    /// Waits until the counter is `wait` past the 64-bit start at DATA:
    /// top: call [DATA+8] (KeQueryPerformanceCounter); sub eax, [DATA];
    /// sbb edx, [DATA+4]; jnz out; cmp eax, wait; jb top; out: hlt.
    fn counter_wait(wait: u32) -> Mem {
        let mut c = vec![0xFF, 0x15];
        c.extend((DATA + 8).to_le_bytes());
        c.extend([0x2B, 0x05]);
        c.extend(DATA.to_le_bytes());
        c.extend([0x1B, 0x15]);
        c.extend((DATA + 4).to_le_bytes());
        c.extend([0x75, 0x07, 0x3D]);
        c.extend(wait.to_le_bytes());
        c.extend([0x72, 0xE5, 0xF4]);
        let m = Mem::new(&c);
        m.w32(DATA + 8, 0x3_0000 + KE_QUERY_PERFORMANCE_COUNTER);
        m
    }

    #[test]
    fn a_loop_that_waits_for_the_counter_holds_until_its_time() {
        for (start, now) in [(1_000_000u64, 1_000_100u64), (0xFFFF_FF00, 0x1_0000_0050), (5, 5)] {
            let m = counter_wait(1000);
            m.w32(DATA, start as u32);
            m.w32(DATA + 4, (start >> 32) as u32);
            let proof = m.walk_at(&regs_at(CODE), now).expect("a wait until a time");
            // The last reading at which it still loops: 999 past the start.
            assert_eq!(proof.until, Some(start + 999), "from {start:#x} at {now:#x}");
            // A later look that reads past that is no longer the same walk.
            let read = |a: u32, buf: &mut [u8]| {
                let mm = m.0.borrow();
                buf.copy_from_slice(&mm[a as usize..a as usize + buf.len()]);
                true
            };
            for (t, holds) in [(start + 999, true), (start + 1000, false)] {
                let env = Env {
                    read: &read,
                    trap: (0x3_0000, 0x3_1000),
                    alone: true,
                    kernel: &Counter(t),
                };
                assert_eq!(proof.holds(&regs_at(CODE), &env), holds, "at {t:#x}");
            }
        }
        // Its time has come: it leaves, no proof.
        let m = counter_wait(1000);
        m.w32(DATA, 100);
        assert!(m.walk_at(&regs_at(CODE), 1100).is_err());
    }

    #[test]
    fn a_loop_that_waits_for_the_tsc_holds_until_its_time() {
        // top: rdtsc; sub eax, [DATA]; sbb edx, [DATA+4]; jnz out;
        // cmp eax, 1000; jb top; out: hlt
        let mut c = vec![0x0F, 0x31, 0x2B, 0x05];
        c.extend(DATA.to_le_bytes());
        c.extend([0x1B, 0x15]);
        c.extend((DATA + 4).to_le_bytes());
        c.extend([0x75, 0x07, 0x3D]);
        c.extend(1000u32.to_le_bytes());
        c.extend([0x72, 0xE9, 0xF4]);
        let m = Mem::new(&c);
        let start = 0x1_FFFF_FF00u64;
        m.w32(DATA, start as u32);
        m.w32(DATA + 4, (start >> 32) as u32);
        let proof = m.walk_at(&regs_at(CODE), start + 0x150).expect("a wait until a time");
        assert_eq!((proof.until, proof.clock), (Some(start + 999), Clock::Tsc));
        // A kernel that cannot say the TSC: no proof.
        let read = |a: u32, buf: &mut [u8]| {
            let mm = m.0.borrow();
            buf.copy_from_slice(&mm[a as usize..a as usize + buf.len()]);
            true
        };
        let env = Env { read: &read, trap: (0x3_0000, 0x3_1000), alone: true, kernel: &NoObjects };
        assert_eq!(
            prove_wait_loop(&regs_at(CODE), &env).map(|_| ()),
            Err(Miss { why: Why::Clock, at: CODE })
        );
    }

    /// A counter wait that keeps its reading in its caller's frame, at
    /// `[esp+8]`: `read_first` reads what was there before it stores.
    fn wait_keeping_the_reading(read_first: bool) -> Mem {
        let mut c = Vec::new();
        if read_first {
            c.extend([0x8B, 0x4C, 0x24, 0x08]); // mov ecx, [esp+8]
        }
        c.extend([0xFF, 0x15]); // call [DATA+8]
        c.extend((DATA + 8).to_le_bytes());
        c.extend([0x89, 0x44, 0x24, 0x08]); // mov [esp+8], eax
        if !read_first {
            c.extend([0x8B, 0x44, 0x24, 0x08]); // mov eax, [esp+8]
        }
        c.extend([0x2B, 0x05]); // sub eax, [DATA]
        c.extend(DATA.to_le_bytes());
        c.extend([0x3D]); // cmp eax, 1000
        c.extend(1000u32.to_le_bytes());
        c.extend([0x72, 0xE5, 0xF4]); // jb top; hlt
        let m = Mem::new(&c);
        m.w32(DATA + 8, 0x3_0000 + KE_QUERY_PERFORMANCE_COUNTER);
        m.w32(DATA, 50_000);
        m.w32(0x8008, 12_345); // an older reading
        m
    }

    #[test]
    fn a_loop_that_sleeps_for_no_time_is_a_yield() {
        // top: push DATA; push 0; push 1; call [DATA+8]; cmp [DATA+16], 0;
        // je top; hlt: Sleep(0) until a flag is set.
        let mut c = vec![0x68];
        c.extend(DATA.to_le_bytes());
        c.extend([0x6A, 0x00, 0x6A, 0x01, 0xFF, 0x15]);
        c.extend((DATA + 8).to_le_bytes());
        c.extend([0x83, 0x3D]);
        c.extend((DATA + 16).to_le_bytes());
        c.extend([0x00, 0x74, 0xE8, 0xF4]);
        let m = Mem::new(&c);
        m.w32(DATA + 8, 0x3_0000 + KE_DELAY_EXECUTION_THREAD);
        assert!(m.proves(&regs_at(CODE)), "an interval of zero, nothing else ready");
        // A real delay is a wait of the kernel's: no proof.
        m.w32(DATA, (-10_000i32) as u32);
        m.w32(DATA + 4, u32::MAX);
        assert!(!m.proves(&regs_at(CODE)));
    }

    #[test]
    fn a_reading_written_over_the_stack_pointer_before_it_is_read_holds() {
        let m = wait_keeping_the_reading(false);
        let proof = m.walk_at(&regs_at(CODE), 50_100).expect("the older reading is never read");
        assert_eq!(proof.until, Some(50_999));
        // What a pass reads before it writes it has to be as it was.
        let m = wait_keeping_the_reading(true);
        assert!(m.walk_at(&regs_at(CODE), 50_100).is_err());
    }

    #[test]
    fn a_wait_storing_clock_outside_stack_records_clock_writes() {
        // top: rdtsc; mov [DATA+16], eax; sub eax, [DATA]; cmp eax, 1000; jb top; hlt
        let mut c = vec![0x0F, 0x31, 0xA3];
        c.extend((DATA + 16).to_le_bytes());
        c.extend([0x2B, 0x05]);
        c.extend(DATA.to_le_bytes());
        c.extend([0x3D]);
        c.extend(1000u32.to_le_bytes());
        c.extend([0x72, 0xEC, 0xF4]);
        let m = Mem::new(&c);
        m.w32(DATA, 50_000);
        m.w32(DATA + 16, 12_345);
        let proof = m.walk_at(&regs_at(CODE), 50_100).expect("write-only clock store proves");
        assert_eq!(proof.until, Some(50_999));
        assert_eq!(proof.clock, Clock::Tsc);
        assert_eq!(proof.clock_writes.len(), 1);
        assert_eq!(proof.clock_writes[0].0, DATA + 16);
        assert!(!proof.clock_writes[0].2);
        assert_eq!(proof.clock_writes[0].1.eval(50_500), 50_500);
        // Materializing a newer reading still satisfies Proof::holds.
        m.w32(DATA + 16, 50_500);
        let read = |a: u32, buf: &mut [u8]| {
            let mm = m.0.borrow();
            buf.copy_from_slice(&mm[a as usize..a as usize + buf.len()]);
            true
        };
        let env =
            Env { read: &read, trap: (0x3_0000, 0x3_1000), alone: true, kernel: &Counter(50_500) };
        assert!(proof.holds(&regs_at(CODE), &env));
    }

    #[test]
    fn a_monotonic_last_tsc_timer_proves_while_a_delta_loop_does_not() {
        // Monotonic wrap-checking 64-bit timer:
        // top: rdtsc; cmp eax, [DATA+16]; jae no_wrap; inc dword [DATA+20];
        // no_wrap: mov [DATA+16], eax; sub eax, [DATA]; cmp eax, 1000; jb top; hlt
        let mut c = vec![0x0F, 0x31, 0x3B, 0x05]; // rdtsc; cmp eax, [DATA+16]
        c.extend((DATA + 16).to_le_bytes());
        c.extend([0x73, 0x06, 0xFF, 0x05]); // jae +6; inc dword [DATA+20]
        c.extend((DATA + 20).to_le_bytes());
        c.extend([0xA3]); // mov [DATA+16], eax
        c.extend((DATA + 16).to_le_bytes());
        c.extend([0x2B, 0x05]); // sub eax, [DATA]
        c.extend(DATA.to_le_bytes());
        c.extend([0x3D]); // cmp eax, 1000
        c.extend(1000u32.to_le_bytes());
        c.extend([0x72, 0xDE, 0xF4]); // jb top (-34); hlt
        let m = Mem::new(&c);
        m.w32(DATA, 50_000);
        m.w32(DATA + 16, 50_050); // previous reading <= now
        m.w32(DATA + 20, 0);
        let proof = m.walk_at(&regs_at(CODE), 50_100).expect("monotonic last-tsc timer proves");
        assert_eq!(proof.until, Some(50_999));
        assert_eq!(proof.clock_writes.len(), 1);
        assert!(proof.clock_writes[0].2, "flagged as read-before-write monotonic");

        // Delta loop depending on the stored previous reading:
        // top: rdtsc; mov ecx, eax; sub ecx, [DATA+16]; mov [DATA+16], eax;
        // cmp ecx, 1000; jb top; hlt
        let mut d = vec![0x0F, 0x31, 0x89, 0xC1, 0x2B, 0x0D];
        d.extend((DATA + 16).to_le_bytes());
        d.extend([0xA3]);
        d.extend((DATA + 16).to_le_bytes());
        d.extend([0x81, 0xF9]);
        d.extend(1000u32.to_le_bytes());
        d.extend([0x72, 0xE9, 0xF4]);
        let md = Mem::new(&d);
        md.w32(DATA + 16, 50_050);
        assert!(md.walk_at(&regs_at(CODE), 50_100).is_err(), "delta loop must be rejected");
    }

    #[test]
    fn unchanged_outside_stores_do_not_trigger_early_bailout() {
        // top: xor eax, eax; mov ecx, 40; mov edi, DATA+64;
        // fill: mov [edi], eax; add edi, 4; dec ecx; jnz fill;
        // cmp dword [DATA], 0; jz top; hlt
        // Writes 160 bytes outside the stack window (> MAX_OUTSIDE_CHANGED_BYTES).
        // When those bytes are already zero, unchanged stores do not trip the
        // early bailout and the wait proves. When they differ, the walk bails
        // early with Why::Store.
        let mut c = vec![0x31, 0xC0, 0xB9]; // xor eax, eax; mov ecx, 40
        c.extend(40u32.to_le_bytes());
        c.push(0xBF); // mov edi, DATA+64
        c.extend((DATA + 64).to_le_bytes());
        let fill = c.len();
        c.extend([0x89, 0x07, 0x83, 0xC7, 0x04, 0x49]); // mov [edi], eax; add edi, 4; dec ecx
        let rel_fill = (fill as isize - (c.len() as isize + 2)) as i8 as u8;
        c.extend([0x75, rel_fill]); // jnz fill
        c.extend([0x83, 0x3D]); // cmp dword [DATA], 0
        c.extend(DATA.to_le_bytes());
        c.push(0x00);
        let rel_top = (-(c.len() as isize + 2)) as i8 as u8;
        c.extend([0x74, rel_top, 0xF4]); // jz top; hlt

        let m = Mem::new(&c);
        let mut r = regs_at(CODE);
        r.gpr[reg::EAX] = 0;
        r.gpr[reg::ECX] = 0;
        r.gpr[reg::EDI] = DATA + 64 + 160;
        assert!(m.walk(&r).is_ok(), "unchanged outside stores must still prove");

        // Now dirty the target buffer so > MAX_OUTSIDE_CHANGED_BYTES actually change.
        for i in 0..40u32 {
            m.w32(DATA + 64 + i * 4, 0xDEAD_BEEF);
        }
        let miss = m.walk(&r).unwrap_err();
        assert_eq!(miss.why, Why::Store);
    }

    #[test]
    fn a_wait_on_milliseconds_holds_until_the_millisecond_that_ends_it() {
        // top: call [DATA+8]; mov ecx, 3375; div ecx; cmp eax, [DATA];
        // jb top; hlt: the counter in milliseconds against a target.
        let mut c = vec![0xFF, 0x15];
        c.extend((DATA + 8).to_le_bytes());
        c.extend([0xB9]);
        c.extend(3375u32.to_le_bytes());
        c.extend([0xF7, 0xF1, 0x3B, 0x05]);
        c.extend(DATA.to_le_bytes());
        c.extend([0x72, 0xEB, 0xF4]);
        let m = Mem::new(&c);
        m.w32(DATA + 8, 0x3_0000 + KE_QUERY_PERFORMANCE_COUNTER);
        m.w32(DATA, 20);
        let proof = m.walk_at(&regs_at(CODE), 3375 * 10 + 5).expect("a wait");
        assert_eq!(proof.until, Some(3375 * 20 - 1), "the last tick of millisecond 19");
        // Its remainder, used, is no proof: it falls back each millisecond.
        // top: call [DATA+8]; mov ecx, 3375; div ecx; cmp edx, 7; jb top; hlt
        let mut c = vec![0xFF, 0x15];
        c.extend((DATA + 8).to_le_bytes());
        c.extend([0xB9]);
        c.extend(3375u32.to_le_bytes());
        c.extend([0xF7, 0xF1, 0x83, 0xFA, 0x07, 0x72, 0xEE, 0xF4]);
        let m = Mem::new(&c);
        m.w32(DATA + 8, 0x3_0000 + KE_QUERY_PERFORMANCE_COUNTER);
        assert_eq!(m.walk_at(&regs_at(CODE), 3375 * 10 + 5).unwrap_err().why, Why::Time(0x83));
    }

    #[test]
    fn the_clock_in_an_instruction_the_walk_does_not_follow_is_no_proof() {
        // top: call [DATA+8]; and eax, 0xFF; cmp eax, 10; jb top; hlt
        let mut c = vec![0xFF, 0x15];
        c.extend((DATA + 8).to_le_bytes());
        c.extend([0x25, 0xFF, 0, 0, 0, 0x83, 0xF8, 0x0A, 0x72, 0xF0, 0xF4]);
        let m = Mem::new(&c);
        m.w32(DATA + 8, 0x3_0000 + KE_QUERY_PERFORMANCE_COUNTER);
        assert_eq!(m.walk_at(&regs_at(CODE), 3).unwrap_err().why, Why::Time(0x25));
        // A loop that keeps the reading in a variable changes it every time.
        // top: call [DATA+8]; mov [DATA], eax; jmp top
        let mut c = vec![0xFF, 0x15];
        c.extend((DATA + 8).to_le_bytes());
        c.extend([0xA3]);
        c.extend(DATA.to_le_bytes());
        c.extend([0xEB, 0xF2]);
        let m = Mem::new(&c);
        m.w32(DATA + 8, 0x3_0000 + KE_QUERY_PERFORMANCE_COUNTER);
        assert!(m.walk_at(&regs_at(CODE), 3).is_err());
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
        // equal, EAX gets the value, ZF is clear and the value is written
        // back, as the processor does.
        let mut c = vec![0x0F, 0xB1, 0x0D];
        c.extend(DATA.to_le_bytes());
        let m = Mem::new(&c);
        m.w32(DATA, 3);
        for (eax, zf, eax_after, stored) in [(3, true, 3, Some(9)), (4, false, 3, Some(3))] {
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
            m.w32(DATA, 0x3_0000 + 127);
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
        assert_eq!(miss(&[&[0x90, 0xFF, 0x15], &data[..]].concat()), (Why::Kernel(127), 1));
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
            "samples 4 proven 1 looks 0 in 0 us (held 0 proven 0) | 2 clock @00000010 | 1 store @00000020"
        );
        assert_eq!(c.take_line(), "samples 0 proven 0 looks 0 in 0 us (held 0 proven 0)");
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

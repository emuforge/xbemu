//! Device register accesses without host faults.
//!
//! A guest access to a device page faults in the host and is replayed by
//! `X64Cpu::device_access`: a signal, a decode and a translation each time,
//! some microseconds, and DirectSound makes hundreds of thousands a second
//! (Fuzion Frenzy's movies poll an APU register). The instruction that
//! faulted becomes a site instead: the blocks holding it are translated again
//! with an exit to `run` before it (`reason::SYSOP`), and `run` does the move
//! (MOV/MOVZX between a register or an immediate and memory) or the compare
//! (TEST/CMP of memory with an immediate or a register: the flags) against
//! the device directly. An instruction that turns out to touch ordinary memory,
//! or is not one of those, goes back to running as translated; after three such
//! strikes it stays so.

use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;

use crate::cache::U32Hasher;

/// Fast hash set for guest site addresses.
pub(crate) type SiteSet = HashSet<u32, BuildHasherDefault<U32Hasher>>;
type SiteMap<V> = HashMap<u32, V, BuildHasherDefault<U32Hasher>>;

/// Most sites kept at once.
const SITES: usize = 4096;
/// Removals after which an instruction is no longer made a site.
const MAX_STRIKES: u8 = 3;

/// The instructions that are sites, those dropped (with their strikes), and
/// those noted since the last [`Sites::take_pending`].
#[derive(Default)]
pub(crate) struct Sites {
    active: SiteSet,
    strikes: SiteMap<u8>,
    pending: Vec<u32>,
}

impl Sites {
    pub(crate) fn active(&self) -> &SiteSet {
        &self.active
    }

    pub(crate) fn is_site(&self, eip: u32) -> bool {
        self.active.contains(&eip)
    }

    /// A device access at `eip` ran the slow way: it is to become a site.
    pub(crate) fn note(&mut self, eip: u32) {
        if eip != 0 && eip < 0x8000_0000 && !self.active.contains(&eip) && self.pending.len() < 64 {
            self.pending.push(eip);
        }
    }

    pub(crate) fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// The instructions noted that become sites now: their blocks are to be
    /// translated again.
    pub(crate) fn take_pending(&mut self) -> Vec<u32> {
        let mut added = Vec::new();
        for eip in std::mem::take(&mut self.pending) {
            if self.active.len() >= SITES
                || self.active.contains(&eip)
                || self.strikes.get(&eip).is_some_and(|&n| n >= MAX_STRIKES)
            {
                continue;
            }
            self.active.insert(eip);
            added.push(eip);
        }
        added
    }

    /// The site at `eip` is no move against a device after all. Whether it
    /// was one: its blocks are to be translated again.
    pub(crate) fn drop_site(&mut self, eip: u32) -> bool {
        if !self.active.remove(&eip) {
            return false;
        }
        *self.strikes.entry(eip).or_default() += 1;
        true
    }
}

/// A decoded site instruction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Op {
    /// Its length in bytes.
    pub(crate) len: u32,
    /// 1, 2 or 4.
    pub(crate) bytes: u32,
    pub(crate) store: bool,
    /// A store of `immv`.
    pub(crate) imm: bool,
    pub(crate) immv: u32,
    /// The register operand (x86 encoding); `None` for a moffs form (EAX).
    pub(crate) reg: Option<usize>,
    /// MOVZX.
    pub(crate) zx: bool,
    /// TEST or CMP of memory against `immv` or `reg`: the flags set.
    pub(crate) cmp: Option<Cmp>,
    /// Compare against `reg` instead of `immv`.
    pub(crate) cmp_reg: bool,
    /// `CMP reg, memory`: the register is the left operand.
    pub(crate) cmp_swap: bool,
    /// The memory operand's address, FS's base added.
    pub(crate) addr: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cmp {
    Test,
    Cmp,
}

fn rd32(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

/// The effective address of a ModRM memory operand (32-bit addressing): the
/// address, the bytes the ModRM, SIB and displacement take, and the `reg`
/// field. `None` for a register operand.
fn modrm_addr(gregs: &[u32; 8], p: &[u8]) -> Option<(u32, u32, usize)> {
    let m = p[0];
    let (md, rm) = (m >> 6, m & 7);
    let reg = usize::from((m >> 3) & 7);
    if md == 3 {
        return None;
    }
    let mut n = 1;
    let mut a = 0u32;
    if rm == 4 {
        let sib = p[n];
        n += 1;
        let (scale, index, base) = (sib >> 6, (sib >> 3) & 7, sib & 7);
        if index != 4 {
            a = a.wrapping_add(gregs[usize::from(index)] << scale);
        }
        if base == 5 && md == 0 {
            a = a.wrapping_add(rd32(&p[n..]));
            n += 4;
        } else {
            a = a.wrapping_add(gregs[usize::from(base)]);
        }
    } else if rm == 5 && md == 0 {
        a = rd32(&p[n..]);
        n += 4;
    } else {
        a = gregs[usize::from(rm)];
    }
    if md == 1 {
        a = a.wrapping_add(p[n] as i8 as u32);
        n += 1;
    } else if md == 2 {
        a = a.wrapping_add(rd32(&p[n..]));
        n += 4;
    }
    Some((a, n as u32, reg))
}

/// Decodes the instruction in `p` (15 bytes from its address), with the
/// registers it addresses memory with and FS's base. `None`: not a move or
/// compare this handles.
pub(crate) fn decode(gregs: &[u32; 8], fs_base: u32, p: &[u8; 15]) -> Option<Op> {
    let mut i = 0usize;
    let mut op16 = false;
    let mut seg = 0u32;
    loop {
        if i >= 4 {
            return None;
        }
        match p[i] {
            0x66 => op16 = true,
            0x64 => seg = fs_base,
            0x2E | 0x36 | 0x3E | 0x26 => {} // flat
            _ => break,
        }
        i += 1;
    }
    let mut op = Op::default();
    let opc = p[i];
    i += 1;
    match opc {
        0x88..=0x8B => {
            let (addr, n, reg) = modrm_addr(gregs, &p[i..])?;
            i += n as usize;
            op.addr = addr;
            op.reg = Some(reg);
            op.store = opc == 0x89 || opc == 0x88;
            op.bytes = if opc & 1 != 0 { if op16 { 2 } else { 4 } } else { 1 };
        }
        0xC7 | 0xC6 => {
            if (p[i] >> 3) & 7 != 0 {
                return None;
            }
            let (addr, n, _) = modrm_addr(gregs, &p[i..])?;
            i += n as usize;
            op.addr = addr;
            op.store = true;
            op.imm = true;
            op.bytes = if opc == 0xC6 {
                1
            } else if op16 {
                2
            } else {
                4
            };
            op.immv = imm(&p[i..], op.bytes);
            i += op.bytes as usize;
        }
        // TEST r/m, imm; CMP r/m, imm
        0xF7 | 0xF6 | 0x81 | 0x83 | 0x80 => {
            let ext = (p[i] >> 3) & 7;
            let test = opc == 0xF7 || opc == 0xF6;
            if if test { ext != 0 } else { ext != 7 } {
                return None;
            }
            let (addr, n, _) = modrm_addr(gregs, &p[i..])?;
            i += n as usize;
            op.addr = addr;
            op.cmp = Some(if test { Cmp::Test } else { Cmp::Cmp });
            op.bytes = if opc == 0xF6 || opc == 0x80 {
                1
            } else if op16 {
                2
            } else {
                4
            };
            if opc == 0x83 {
                op.immv = p[i] as i8 as u32; // sign-extended
                i += 1;
            } else {
                op.immv = imm(&p[i..], op.bytes);
                i += op.bytes as usize;
            }
        }
        // CMP r/m, reg; CMP reg, r/m; TEST r/m, reg
        // DirectSound polls the APU's method FIFO with `CMP [0xFE820010], ECX`
        // (Project Gotham Racing executes it thousands of times per frame).
        0x38..=0x3B | 0x84 | 0x85 => {
            let (addr, n, reg) = modrm_addr(gregs, &p[i..])?;
            i += n as usize;
            op.addr = addr;
            op.reg = Some(reg);
            op.cmp = Some(if opc >= 0x84 { Cmp::Test } else { Cmp::Cmp });
            op.cmp_reg = true;
            op.cmp_swap = opc == 0x3A || opc == 0x3B;
            op.bytes = if opc & 1 != 0 { if op16 { 2 } else { 4 } } else { 1 };
        }
        0xA0..=0xA3 => {
            op.addr = rd32(&p[i..]);
            i += 4;
            op.reg = None;
            op.store = opc == 0xA3 || opc == 0xA2;
            op.bytes = if opc & 1 != 0 { if op16 { 2 } else { 4 } } else { 1 };
        }
        0x0F => {
            if p[i] != 0xB6 && p[i] != 0xB7 {
                return None;
            }
            op.bytes = if p[i] == 0xB6 { 1 } else { 2 };
            i += 1;
            let (addr, n, reg) = modrm_addr(gregs, &p[i..])?;
            i += n as usize;
            if op16 {
                return None; // MOVZX r16: not worth it
            }
            op.addr = addr;
            op.reg = Some(reg);
            op.zx = true;
        }
        _ => return None,
    }
    op.addr = op.addr.wrapping_add(seg);
    op.len = i as u32;
    Some(op)
}

fn imm(p: &[u8], bytes: u32) -> u32 {
    match bytes {
        1 => u32::from(p[0]),
        2 => u32::from(p[0]) | u32::from(p[1]) << 8,
        _ => rd32(p),
    }
}

/// A register's value at `bytes` wide: for one byte, AL CL DL BL AH CH DH BH.
pub(crate) fn get_reg(gregs: &[u32; 8], reg: usize, bytes: u32) -> u32 {
    if bytes == 1 {
        let v = gregs[reg & 3];
        return if reg < 4 { v & 0xFF } else { (v >> 8) & 0xFF };
    }
    let v = gregs[reg];
    if bytes == 2 { v & 0xFFFF } else { v }
}

/// The register `reg` with `v` written at `bytes` wide.
pub(crate) fn set_reg(gregs: &[u32; 8], reg: usize, bytes: u32, v: u32) -> (usize, u32) {
    match bytes {
        1 => {
            let old = gregs[reg & 3];
            let new = if reg < 4 {
                (old & !0xFF) | (v & 0xFF)
            } else {
                (old & !0xFF00) | ((v & 0xFF) << 8)
            };
            (reg & 3, new)
        }
        2 => (reg, (gregs[reg] & !0xFFFF) | (v & 0xFFFF)),
        _ => (reg, v),
    }
}

/// EFLAGS after TEST (a & b) or CMP (a - b) of `bytes`-wide values: CF PF
/// AF ZF SF OF as the processor sets them (AF clear after TEST), the rest
/// kept.
pub(crate) fn cmp_flags(old: u32, kind: Cmp, a: u32, b: u32, bytes: u32) -> u32 {
    let mask = if bytes == 4 { u32::MAX } else { (1u32 << (8 * bytes)) - 1 };
    let sign = 1u32 << (8 * bytes - 1);
    let (a, b) = (a & mask, b & mask);
    let r = match kind {
        Cmp::Test => a & b,
        Cmp::Cmp => a.wrapping_sub(b) & mask,
    };
    let mut fl = 0;
    if kind == Cmp::Cmp {
        fl |= u32::from(a < b); // CF: a borrow
        if (a ^ b) & (a ^ r) & sign != 0 {
            fl |= 0x800; // OF
        }
        if (a ^ b ^ r) & 0x10 != 0 {
            fl |= 0x010; // AF
        }
    }
    if (r & 0xFF).count_ones() % 2 == 0 {
        fl |= 0x004; // PF: even parity
    }
    if r == 0 {
        fl |= 0x040; // ZF
    }
    if r & sign != 0 {
        fl |= 0x080; // SF
    }
    (old & !0x8D5) | fl
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_moves_and_compares_decode_with_their_addresses() {
        let mut g = [0u32; 8];
        g[6] = 0xFE82_0000; // esi
        let bytes = |b: &[u8]| {
            let mut p = [0u8; 15];
            p[..b.len()].copy_from_slice(b);
            p
        };
        // mov eax, [esi+0x10]
        let op = decode(&g, 0, &bytes(&[0x8B, 0x46, 0x10])).unwrap();
        assert_eq!(
            (op.addr, op.len, op.bytes, op.reg, op.store),
            (0xFE82_0010, 3, 4, Some(0), false)
        );
        // mov word [esi+2], cx
        let op = decode(&g, 0, &bytes(&[0x66, 0x89, 0x4E, 0x02])).unwrap();
        assert_eq!(
            (op.addr, op.len, op.bytes, op.reg, op.store),
            (0xFE82_0002, 4, 2, Some(1), true)
        );
        // mov dword [esi+0x14], 0xdeadbeef
        let op = decode(&g, 0, &bytes(&[0xC7, 0x46, 0x14, 0xEF, 0xBE, 0xAD, 0xDE])).unwrap();
        assert_eq!((op.addr, op.len, op.imm, op.immv), (0xFE82_0014, 7, true, 0xDEAD_BEEF));
        // cmp dword [esi], -1 (83 /7 ib, sign-extended)
        let op = decode(&g, 0, &bytes(&[0x83, 0x3E, 0xFF])).unwrap();
        assert_eq!((op.cmp, op.immv, op.len), (Some(Cmp::Cmp), u32::MAX, 3));
        // movzx edi, byte [esi+8]
        let op = decode(&g, 0, &bytes(&[0x0F, 0xB6, 0x7E, 0x08])).unwrap();
        assert_eq!((op.zx, op.bytes, op.reg, op.len), (true, 1, Some(7), 4));
        // mov eax, fs:[0x20]
        let op = decode(&g, 0x8000_0000, &bytes(&[0x64, 0xA1, 0x20, 0, 0, 0])).unwrap();
        assert_eq!((op.addr, op.reg, op.len), (0x8000_0020, None, 6));
        // add [esi], eax: not one of them
        assert_eq!(decode(&g, 0, &bytes(&[0x01, 0x06])), None);
        // mov eax, ebx: no memory
        assert_eq!(decode(&g, 0, &bytes(&[0x8B, 0xC3])), None);

        // cmp [esi+0x10], ecx (39 4E 10)
        let op = decode(&g, 0, &bytes(&[0x39, 0x4E, 0x10])).unwrap();
        assert_eq!(
            (op.addr, op.len, op.bytes, op.reg, op.cmp, op.cmp_reg, op.cmp_swap),
            (0xFE82_0010, 3, 4, Some(1), Some(Cmp::Cmp), true, false)
        );
        // cmp byte [esi+3], ah (38 66 03)
        let op = decode(&g, 0, &bytes(&[0x38, 0x66, 0x03])).unwrap();
        assert_eq!(
            (op.addr, op.len, op.bytes, op.reg, op.cmp, op.cmp_reg, op.cmp_swap),
            (0xFE82_0003, 3, 1, Some(4), Some(Cmp::Cmp), true, false)
        );
        // cmp al, byte [esi+5] (3A 46 05)
        let op = decode(&g, 0, &bytes(&[0x3A, 0x46, 0x05])).unwrap();
        assert_eq!(
            (op.addr, op.len, op.bytes, op.reg, op.cmp, op.cmp_reg, op.cmp_swap),
            (0xFE82_0005, 3, 1, Some(0), Some(Cmp::Cmp), true, true)
        );
        // cmp dx, word [esi+6] (66 3B 56 06)
        let op = decode(&g, 0, &bytes(&[0x66, 0x3B, 0x56, 0x06])).unwrap();
        assert_eq!(
            (op.addr, op.len, op.bytes, op.reg, op.cmp, op.cmp_reg, op.cmp_swap),
            (0xFE82_0006, 4, 2, Some(2), Some(Cmp::Cmp), true, true)
        );
        // test byte [esi+7], bl (84 5E 07)
        let op = decode(&g, 0, &bytes(&[0x84, 0x5E, 0x07])).unwrap();
        assert_eq!(
            (op.addr, op.len, op.bytes, op.reg, op.cmp, op.cmp_reg, op.cmp_swap),
            (0xFE82_0007, 3, 1, Some(3), Some(Cmp::Test), true, false)
        );
        // test word [esi+8], di (66 85 7E 08)
        let op = decode(&g, 0, &bytes(&[0x66, 0x85, 0x7E, 0x08])).unwrap();
        assert_eq!(
            (op.addr, op.len, op.bytes, op.reg, op.cmp, op.cmp_reg, op.cmp_swap),
            (0xFE82_0008, 4, 2, Some(7), Some(Cmp::Test), true, false)
        );
        // test dword [esi+0x10], ecx (85 4E 10)
        let op = decode(&g, 0, &bytes(&[0x85, 0x4E, 0x10])).unwrap();
        assert_eq!(
            (op.addr, op.len, op.bytes, op.reg, op.cmp, op.cmp_reg, op.cmp_swap),
            (0xFE82_0010, 3, 4, Some(1), Some(Cmp::Test), true, false)
        );
        // cmp eax, ebx (reg-reg): not decoded
        assert_eq!(decode(&g, 0, &bytes(&[0x39, 0xD8])), None);
        // test eax, ebx (reg-reg): not decoded
        assert_eq!(decode(&g, 0, &bytes(&[0x85, 0xD8])), None);
    }

    #[test]
    fn compares_set_the_flags_as_the_processor_does() {
        // cmp 1, 2: borrow, sign, odd parity of 0xff
        assert_eq!(cmp_flags(0, Cmp::Cmp, 1, 2, 4), 0x001 | 0x080 | 0x004 | 0x010);
        // test 0x80, 0x80 at a byte: sign, not zero, parity odd
        assert_eq!(cmp_flags(0x8D5, Cmp::Test, 0x80, 0x80, 1), 0x080);
        // cmp equal: zero, even parity; other flags kept
        assert_eq!(cmp_flags(0x200, Cmp::Cmp, 5, 5, 4), 0x200 | 0x040 | 0x004);
        // signed overflow: 0x80000000 - 1
        assert_eq!(cmp_flags(0, Cmp::Cmp, 0x8000_0000, 1, 4) & 0x800, 0x800);
    }
}

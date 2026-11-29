//! MMX instructions with an operand-size prefix (`66 0F xx`).
//!
//! The console's processor has no SSE2 and ignores the prefix. The host's
//! processor runs SSE2's instruction, on an XMM register and with a 16-byte
//! operand that has to be aligned: a general protection fault for an address
//! that the console reads. Dr. Muto adds a pixel with one (`66 0F DC`,
//! PADDUSB) between two that move it (`66 0F 6E`, `66 0F 7E`).
//!
//! Nothing tells this backend of the ones that do not fault, so a title's
//! run of them works in XMM registers, and one that does fault has to as
//! well. The guest runs it on an aligned copy of the eight bytes that the
//! console reads. Only instructions whose low 64 bits are MMX's result are
//! taken: those that work on each part by itself. The others (the packs, the
//! unpacks, the shuffles) stay a fault, as a wrong result is worse.

use xb_cpu::{Regs, reg};

use super::tables::OPERAND_VA;

/// An instruction that faulted on its operand's alignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Unaligned {
    /// Where the operand is.
    pub address: u32,
    /// The instruction's length.
    pub len: u32,
    op: u8,
    xmm: u8,
}

/// The opcodes after `66 0F` that load their operand and whose low 64 bits
/// are the same for MMX and SSE2.
const fn low_half_is_mmx(op: u8) -> bool {
    matches!(op,
        0x64..=0x66 | 0x6F | 0x74..=0x76 // compares, MOVQ
        | 0xD1..=0xD5 | 0xD8..=0xE5 // shifts, multiplies, logic, averages
        | 0xE8..=0xEF | 0xF1..=0xF6 | 0xF8..=0xFE)
}

impl Unaligned {
    /// The instruction `code` (as much of it as can be read) holds at
    /// `regs.eip`, if it is one of these and its operand is in memory.
    pub fn decode(code: &[u8], regs: &Regs) -> Option<Self> {
        let &[0x66, 0x0F, op, modrm, ref rest @ ..] = code else { return None };
        let (mode, rm) = (modrm >> 6, usize::from(modrm & 7));
        if !low_half_is_mmx(op) || mode == 3 {
            return None;
        }
        let mut at = 0;
        let mut address = 0u32;
        let mut base = Some(rm);
        if rm == reg::ESP {
            let sib = *rest.first()?;
            at = 1;
            let index = usize::from((sib >> 3) & 7);
            if index != reg::ESP {
                address = regs.gpr[index] << (sib >> 6);
            }
            base = Some(usize::from(sib & 7));
        }
        let wide = mode == 2 || (mode == 0 && base == Some(reg::EBP));
        if mode == 0 && wide {
            base = None;
        }
        if let Some(base) = base {
            address = address.wrapping_add(regs.gpr[base]);
        }
        if wide {
            let bytes = rest.get(at..at + 4)?;
            address = address.wrapping_add(u32::from_le_bytes(bytes.try_into().ok()?));
            at += 4;
        } else if mode == 1 {
            address = address.wrapping_add(*rest.get(at)? as i8 as u32);
            at += 1;
        }
        // Aligned, the fault has another reason.
        let len = 4 + at as u32;
        (address & 15 != 0).then_some(Self { address, len, op, xmm: (modrm >> 3) & 7 })
    }

    /// The same instruction on [`OPERAND_VA`], then `HLT`.
    pub fn stub(&self) -> [u8; 9] {
        let [a, b, c, d] = OPERAND_VA.to_le_bytes();
        [0x66, 0x0F, self.op, self.xmm << 3 | 5, a, b, c, d, 0xF4]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_operand_s_address_and_the_length_follow_the_addressing_mode() {
        let mut r = Regs::default();
        r.gpr[reg::EDX] = 0x1001;
        r.gpr[reg::EBP] = 0x2000;
        r.gpr[reg::ESP] = 0x3000;
        r.gpr[reg::ECX] = 3;
        let at = |modrm: &[u8]| {
            let mut code = vec![0x66, 0x0F, 0xDC];
            code.extend(modrm);
            code.push(0x90);
            Unaligned::decode(&code, &r).map(|u| (u.address, u.len))
        };
        assert_eq!(at(&[0x02]), Some((0x1001, 4))); // [edx]
        assert_eq!(at(&[0x42, 0xFF]), None, "[edx-1] is aligned");
        assert_eq!(at(&[0x42, 0x01]), Some((0x1002, 5))); // [edx+1]
        assert_eq!(at(&[0x82, 4, 0, 0, 0]), Some((0x1005, 8))); // [edx+4], long
        assert_eq!(at(&[0x05, 8, 0, 1, 0]), Some((0x1_0008, 8))); // [0x10008]
        assert_eq!(at(&[0x44, 0x24, 0x08]), Some((0x3008, 6))); // [esp+8]
        assert_eq!(at(&[0x04, 0x8A]), Some((0x100D, 5))); // [edx+ecx*4]
        assert_eq!(at(&[0x04, 0x8D, 5, 0, 0, 0]), Some((0x11, 9))); // [ecx*4+5]
        assert_eq!(at(&[0x44, 0x8D, 0x01]), Some((0x200D, 6))); // [ebp+ecx*4+1]
        assert_eq!(at(&[0xC1]), None, "a register");
        assert_eq!(Unaligned::decode(&[0x66, 0x0F, 0xDC], &r), None, "cut short");
    }

    #[test]
    fn an_instruction_whose_low_half_differs_is_left_alone() {
        let mut r = Regs::default();
        r.gpr[reg::EDX] = 0x1001;
        // PUNPCKLBW, PACKSSWB, PUNPCKHDQ, PACKSSDW, PSHUFD, MOVD, a store, MOVNTDQ.
        for op in [0x60, 0x63, 0x6A, 0x6B, 0x70, 0x6E, 0x7E, 0x7F, 0xE6, 0xE7, 0xF7] {
            assert_eq!(Unaligned::decode(&[0x66, 0x0F, op, 0x02], &r), None, "{op:02x}");
        }
        assert!(Unaligned::decode(&[0x66, 0x0F, 0xDC, 0x02], &r).is_some());
        assert_eq!(Unaligned::decode(&[0x0F, 0xDC, 0x02, 0x90], &r), None, "no prefix");
    }
}

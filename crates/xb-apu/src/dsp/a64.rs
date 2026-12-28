//! Minimal AArch64 machine-code emitter for the DSP56300 JIT recompiler.

/// AArch64 condition codes (`b.<cond>`, `cset`, `csel`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Cc {
    Eq = 0,
    Ne = 1,
    Hs = 2,
    Lo = 3,
    Mi = 4,
    Pl = 5,
    Vs = 6,
    #[allow(dead_code)]
    Vc = 7,
    Hi = 8,
    #[allow(dead_code)]
    Ls = 9,
    Ge = 10,
    Lt = 11,
    Gt = 12,
    Le = 13,
}

/// Growing buffer of 32-bit AArch64 instructions.
#[derive(Default)]
pub(super) struct Asm {
    pub(super) code: Vec<u32>,
    base: usize,
}

impl Asm {
    pub(super) fn with_capacity(words: usize) -> Self {
        Self { code: Vec::with_capacity(words), base: 0 }
    }

    pub(super) fn reset(&mut self, base: usize) {
        self.code.clear();
        self.base = base;
    }

    #[inline]
    pub(super) fn emit(&mut self, w: u32) -> usize {
        self.code.push(w);
        self.code.len() - 1
    }

    #[inline]
    pub(super) fn pos(&self) -> usize {
        self.code.len()
    }

    #[inline]
    pub(super) fn abs_addr(&self, word_pos: usize) -> usize {
        self.base + 4 * word_pos
    }

    pub(super) fn words(&self) -> &[u32] {
        &self.code
    }

    // ---- Loads and stores ----

    /// `ldr wT, [xN, #off]` (`off` multiple of 4, `< 16384`).
    pub(super) fn ldr_w(&mut self, t: u32, n: u32, off: u32) {
        debug_assert!(off.is_multiple_of(4) && off < 16384);
        self.emit(0xB940_0000 | (off / 4) << 10 | n << 5 | t);
    }

    /// `str wT, [xN, #off]`.
    pub(super) fn str_w(&mut self, t: u32, n: u32, off: u32) {
        debug_assert!(off.is_multiple_of(4) && off < 16384);
        self.emit(0xB900_0000 | (off / 4) << 10 | n << 5 | t);
    }

    /// `ldrh wT, [xN, #off]` (`off` even, `< 8192`).
    pub(super) fn ldrh(&mut self, t: u32, n: u32, off: u32) {
        debug_assert!(off.is_multiple_of(2) && off < 8192);
        self.emit(0x7940_0000 | (off / 2) << 10 | n << 5 | t);
    }

    /// `ldr wT, [xN, xM, lsl #2]`.
    pub(super) fn ldr_w_idx4(&mut self, t: u32, n: u32, m: u32) {
        self.emit(0xB860_7800 | m << 16 | n << 5 | t);
    }

    /// `str wT, [xN, xM, lsl #2]`.
    pub(super) fn str_w_idx4(&mut self, t: u32, n: u32, m: u32) {
        self.emit(0xB820_7800 | m << 16 | n << 5 | t);
    }

    /// `ldr xT, [xN, xM, lsl #3]`.
    pub(super) fn ldr_x_idx8(&mut self, t: u32, n: u32, m: u32) {
        self.emit(0xF860_7800 | m << 16 | n << 5 | t);
    }

    /// `ldrb wT, [xN, xM]`.
    pub(super) fn ldrb_idx(&mut self, t: u32, n: u32, m: u32) {
        self.emit(0x3860_6800 | m << 16 | n << 5 | t);
    }

    // ---- Immediates and moves ----

    /// Loads a 32-bit constant into `wD` (zero-extended to `xD`).
    pub(super) fn mov_w_imm(&mut self, d: u32, imm: u32) {
        let (lo, hi) = (imm & 0xFFFF, imm >> 16);
        if lo == 0 && hi != 0 {
            self.emit(0x5280_0000 | 1 << 21 | hi << 5 | d);
            return;
        }
        self.emit(0x5280_0000 | lo << 5 | d);
        if hi != 0 {
            self.emit(0x7280_0000 | 1 << 21 | hi << 5 | d);
        }
    }

    /// Loads a 64-bit constant into `xD`.
    pub(super) fn mov_x_imm(&mut self, d: u32, imm: u64) {
        if imm == 0 {
            self.emit(0xD280_0000 | d);
            return;
        }
        let mut first = true;
        for shift in 0..4u32 {
            let chunk = ((imm >> (16 * shift)) & 0xFFFF) as u32;
            if chunk != 0 {
                let op = if first { 0xD280_0000 } else { 0xF280_0000 };
                self.emit(op | shift << 21 | chunk << 5 | d);
                first = false;
            }
        }
    }

    /// `mov wD, wM`.
    pub(super) fn mov_w(&mut self, d: u32, m: u32) {
        self.emit(0x2A00_03E0 | m << 16 | d);
    }

    /// `mov xD, xM`.
    pub(super) fn mov_x(&mut self, d: u32, m: u32) {
        self.emit(0xAA00_03E0 | m << 16 | d);
    }

    // ---- Arithmetic ----

    /// `add wD, wN, wM`.
    pub(super) fn add_w(&mut self, d: u32, n: u32, m: u32) {
        self.emit(0x0B00_0000 | m << 16 | n << 5 | d);
    }

    /// `sub wD, wN, wM`.
    pub(super) fn sub_w(&mut self, d: u32, n: u32, m: u32) {
        self.emit(0x4B00_0000 | m << 16 | n << 5 | d);
    }

    /// `add wD, wN, #imm` (`imm < 4096`).
    pub(super) fn add_w_imm(&mut self, d: u32, n: u32, imm: u32) {
        debug_assert!(imm < 4096);
        self.emit(0x1100_0000 | imm << 10 | n << 5 | d);
    }

    /// `sub wD, wN, #imm` (`imm < 4096`).
    pub(super) fn sub_w_imm(&mut self, d: u32, n: u32, imm: u32) {
        debug_assert!(imm < 4096);
        self.emit(0x5100_0000 | imm << 10 | n << 5 | d);
    }

    /// `add xD, xN, xM`.
    pub(super) fn add_x(&mut self, d: u32, n: u32, m: u32) {
        self.emit(0x8B00_0000 | m << 16 | n << 5 | d);
    }

    /// `add xD, xN, #imm` (`imm < 4096`).
    pub(super) fn add_x_imm(&mut self, d: u32, n: u32, imm: u32) {
        debug_assert!(imm < 4096);
        self.emit(0x9100_0000 | imm << 10 | n << 5 | d);
    }

    /// `adds xD, xN, xM`.
    pub(super) fn adds_x(&mut self, d: u32, n: u32, m: u32) {
        self.emit(0xAB00_0000 | m << 16 | n << 5 | d);
    }

    /// `subs xD, xN, xM`.
    pub(super) fn subs_x(&mut self, d: u32, n: u32, m: u32) {
        self.emit(0xEB00_0000 | m << 16 | n << 5 | d);
    }

    /// `adds xD, xN, #imm` (`imm < 4096`).
    pub(super) fn adds_x_imm(&mut self, d: u32, n: u32, imm: u32) {
        debug_assert!(imm < 4096);
        self.emit(0xB100_0000 | imm << 10 | n << 5 | d);
    }

    /// `subs xD, xN, #imm` (`imm < 4096`).
    pub(super) fn subs_x_imm(&mut self, d: u32, n: u32, imm: u32) {
        debug_assert!(imm < 4096);
        self.emit(0xF100_0000 | imm << 10 | n << 5 | d);
    }

    /// `neg wD, wM`.
    pub(super) fn neg_w(&mut self, d: u32, m: u32) {
        self.emit(0x4B00_03E0 | m << 16 | d);
    }

    /// `neg xD, xM`.
    pub(super) fn neg_x(&mut self, d: u32, m: u32) {
        self.emit(0xCB00_03E0 | m << 16 | d);
    }

    /// `negs xD, xM`.
    pub(super) fn negs_x(&mut self, d: u32, m: u32) {
        self.emit(0xEB00_03E0 | m << 16 | d);
    }

    /// `mvn wD, wM`.
    pub(super) fn mvn_w(&mut self, d: u32, m: u32) {
        self.emit(0x2A20_03E0 | m << 16 | d);
    }

    /// `smull xD, wN, wM`.
    pub(super) fn smull(&mut self, d: u32, n: u32, m: u32) {
        self.emit(0x9B20_7C00 | m << 16 | n << 5 | d);
    }

    // ---- Bitwise ----

    /// `and wD, wN, wM`.
    pub(super) fn and_w(&mut self, d: u32, n: u32, m: u32) {
        self.emit(0x0A00_0000 | m << 16 | n << 5 | d);
    }

    /// `orr wD, wN, wM`.
    pub(super) fn orr_w(&mut self, d: u32, n: u32, m: u32) {
        self.emit(0x2A00_0000 | m << 16 | n << 5 | d);
    }

    /// `eor wD, wN, wM`.
    pub(super) fn eor_w(&mut self, d: u32, n: u32, m: u32) {
        self.emit(0x4A00_0000 | m << 16 | n << 5 | d);
    }

    /// `bic wD, wN, wM`.
    pub(super) fn bic_w(&mut self, d: u32, n: u32, m: u32) {
        self.emit(0x0A20_0000 | m << 16 | n << 5 | d);
    }

    /// `and xD, xN, xM`.
    pub(super) fn and_x(&mut self, d: u32, n: u32, m: u32) {
        self.emit(0x8A00_0000 | m << 16 | n << 5 | d);
    }

    /// `orr xD, xN, xM`.
    pub(super) fn orr_x(&mut self, d: u32, n: u32, m: u32) {
        self.emit(0xAA00_0000 | m << 16 | n << 5 | d);
    }

    /// `eor xD, xN, xM`.
    pub(super) fn eor_x(&mut self, d: u32, n: u32, m: u32) {
        self.emit(0xCA00_0000 | m << 16 | n << 5 | d);
    }

    /// `bic xD, xN, xM`.
    pub(super) fn bic_x(&mut self, d: u32, n: u32, m: u32) {
        self.emit(0x8A20_0000 | m << 16 | n << 5 | d);
    }

    // ---- Shifts & bitfields ----

    /// `lsl wD, wN, #s` (`1..=31`).
    pub(super) fn lsl_w_imm(&mut self, d: u32, n: u32, s: u32) {
        debug_assert!((1..32).contains(&s));
        self.emit(0x5300_0000 | (32 - s) << 16 | (31 - s) << 10 | n << 5 | d);
    }

    /// `lsr wD, wN, #s` (`1..=31`).
    pub(super) fn lsr_w_imm(&mut self, d: u32, n: u32, s: u32) {
        debug_assert!((1..32).contains(&s));
        self.emit(0x5300_7C00 | s << 16 | n << 5 | d);
    }

    /// `asr wD, wN, #s` (`1..=31`).
    pub(super) fn asr_w_imm(&mut self, d: u32, n: u32, s: u32) {
        debug_assert!((1..32).contains(&s));
        self.emit(0x1300_7C00 | s << 16 | n << 5 | d);
    }

    /// `lsl xD, xN, #s` (`1..=63`).
    pub(super) fn lsl_x_imm(&mut self, d: u32, n: u32, s: u32) {
        debug_assert!((1..64).contains(&s));
        self.emit(0xD340_0000 | (64 - s) << 16 | (63 - s) << 10 | n << 5 | d);
    }

    /// `lsr xD, xN, #s` (`1..=63`).
    pub(super) fn lsr_x_imm(&mut self, d: u32, n: u32, s: u32) {
        debug_assert!((1..64).contains(&s));
        self.emit(0xD340_FC00 | s << 16 | n << 5 | d);
    }

    /// `asr xD, xN, #s` (`1..=63`).
    pub(super) fn asr_x_imm(&mut self, d: u32, n: u32, s: u32) {
        debug_assert!((1..64).contains(&s));
        self.emit(0x9340_FC00 | s << 16 | n << 5 | d);
    }

    /// `uxth wD, wN`.
    pub(super) fn uxth(&mut self, d: u32, n: u32) {
        self.emit(0x5300_3C00 | n << 5 | d);
    }

    /// `ubfx xD, xN, #lsb, #width`.
    pub(super) fn ubfx_x(&mut self, d: u32, n: u32, lsb: u32, width: u32) {
        debug_assert!(width > 0 && lsb + width <= 64);
        self.emit(0xD340_0000 | lsb << 16 | (lsb + width - 1) << 10 | n << 5 | d);
    }

    /// `sbfx xD, xN, #lsb, #width`.
    pub(super) fn sbfx_x(&mut self, d: u32, n: u32, lsb: u32, width: u32) {
        debug_assert!(width > 0 && lsb + width <= 64);
        self.emit(0x9340_0000 | lsb << 16 | (lsb + width - 1) << 10 | n << 5 | d);
    }

    // ---- Compares & conditional select ----

    /// `cmp wN, wM`.
    pub(super) fn cmp_w(&mut self, n: u32, m: u32) {
        self.emit(0x6B00_001F | m << 16 | n << 5);
    }

    /// `cmp wN, #imm` (`imm < 4096`).
    pub(super) fn cmp_w_imm(&mut self, n: u32, imm: u32) {
        debug_assert!(imm < 4096);
        self.emit(0x7100_001F | imm << 10 | n << 5);
    }

    /// `cmp xN, xM`.
    pub(super) fn cmp_x(&mut self, n: u32, m: u32) {
        self.emit(0xEB00_001F | m << 16 | n << 5);
    }

    /// `cmp xN, #imm` (`imm < 4096`).
    pub(super) fn cmp_x_imm(&mut self, n: u32, imm: u32) {
        debug_assert!(imm < 4096);
        self.emit(0xF100_001F | imm << 10 | n << 5);
    }

    /// `tst wN, wM`.
    pub(super) fn tst_w(&mut self, n: u32, m: u32) {
        self.emit(0x6A00_001F | m << 16 | n << 5);
    }

    /// `cset wD, <cond>`.
    pub(super) fn cset_w(&mut self, d: u32, cond: Cc) {
        self.emit(0x1A9F_07E0 | ((cond as u32) ^ 1) << 12 | d);
    }

    /// `csel xD, xN, xM, <cond>`.
    pub(super) fn csel_x(&mut self, d: u32, n: u32, m: u32, cond: Cc) {
        self.emit(0x9A80_0000 | m << 16 | (cond as u32) << 12 | n << 5 | d);
    }

    // ---- Branches ----

    /// `b <later>`.
    pub(super) fn b(&mut self) -> usize {
        self.emit(0x1400_0000)
    }

    /// `b.<cond> <later>`.
    pub(super) fn b_cond(&mut self, cond: Cc) -> usize {
        self.emit(0x5400_0000 | (cond as u32))
    }

    /// `cbz wT, <later>`.
    pub(super) fn cbz_w(&mut self, t: u32) -> usize {
        self.emit(0x3400_0000 | t)
    }

    /// `cbnz wT, <later>`.
    pub(super) fn cbnz_w(&mut self, t: u32) -> usize {
        self.emit(0x3500_0000 | t)
    }

    /// `cbnz xT, <later>`.
    pub(super) fn cbnz_x(&mut self, t: u32) -> usize {
        self.emit(0xB500_0000 | t)
    }

    /// `tbz xT, #bit, <later>` (`bit < 64`).
    pub(super) fn tbz_x(&mut self, t: u32, bit: u32) -> usize {
        debug_assert!(bit < 64);
        self.emit(0x3600_0000 | ((bit >> 5) << 31) | ((bit & 31) << 19) | t)
    }

    /// `tbnz xT, #bit, <later>` (`bit < 64`).
    pub(super) fn tbnz_x(&mut self, t: u32, bit: u32) -> usize {
        debug_assert!(bit < 64);
        self.emit(0x3700_0000 | ((bit >> 5) << 31) | ((bit & 31) << 19) | t)
    }

    /// Word encoding of `b target` placed at `here` (within +/-128 MiB).
    pub(super) fn b_far_word(here: usize, target: usize) -> u32 {
        let delta = (target as i64 - here as i64) / 4;
        debug_assert!((-(1 << 25)..(1 << 25)).contains(&delta));
        0x1400_0000 | (delta as u32 & 0x03FF_FFFF)
    }

    /// `b target` from the current PC (`abs_addr(pos())`).
    pub(super) fn b_far(&mut self, target: usize) {
        let here = self.abs_addr(self.pos());
        self.emit(Self::b_far_word(here, target));
    }

    /// `blr xN`.
    pub(super) fn blr(&mut self, n: u32) {
        self.emit(0xD63F_0000 | n << 5);
    }

    /// `br xN`.
    pub(super) fn br(&mut self, n: u32) {
        self.emit(0xD61F_0000 | n << 5);
    }

    /// Patches the branch at word index `at` to target word index `target`.
    pub(super) fn patch(&mut self, at: usize, target: usize) {
        let delta = (target as i64 - at as i64) as u32;
        let w = &mut self.code[at];
        let op = (*w >> 24) & 0x7F;
        *w |= match op {
            0x14..=0x17 => delta & 0x03FF_FFFF,
            0x36 | 0x37 => {
                // Wrong code would run otherwise.
                assert!((-(1 << 13)..1 << 13).contains(&(delta as i32)), "tbz reaches 32 KiB");
                (delta & 0x3FFF) << 5
            }
            _ => (delta & 0x7_FFFF) << 5,
        };
    }

    /// Trampoline prologue: 128-byte frame (`[sp, #0..32]` scratch spill slots,
    /// `[sp, #32..128]` saved `x29..x30`, `x19..x28`).
    pub(super) fn prologue(&mut self) {
        self.emit(0xD102_03FF); // sub sp, sp, #128
        self.emit(0xA902_7BFD); // stp x29, x30, [sp, #32]
        self.emit(0x9100_83FD); // add x29, sp, #32
        self.emit(0xA903_53F3); // stp x19, x20, [sp, #48]
        self.emit(0xA904_5BF5); // stp x21, x22, [sp, #64]
        self.emit(0xA905_63F7); // stp x23, x24, [sp, #80]
        self.emit(0xA906_6BF9); // stp x25, x26, [sp, #96]
        self.emit(0xA907_73FB); // stp x27, x28, [sp, #112]
    }

    /// Trampoline epilogue: restores `x19..x30`, drops 128-byte frame, returns.
    pub(super) fn epilogue(&mut self) {
        self.emit(0xA947_73FB); // ldp x27, x28, [sp, #112]
        self.emit(0xA946_6BF9); // ldp x25, x26, [sp, #96]
        self.emit(0xA945_63F7); // ldp x23, x24, [sp, #80]
        self.emit(0xA944_5BF5); // ldp x21, x22, [sp, #64]
        self.emit(0xA943_53F3); // ldp x19, x20, [sp, #48]
        self.emit(0xA942_7BFD); // ldp x29, x30, [sp, #32]
        self.emit(0x9102_03FF); // add sp, sp, #128
        self.emit(0xD65F_03C0); // ret
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(f: impl FnOnce(&mut Asm)) -> Vec<u32> {
        let mut a = Asm::default();
        f(&mut a);
        a.code
    }

    #[test]
    fn dsp_a64_encodings_match_assembler() {
        assert_eq!(one(|a| a.adds_x(20, 20, 1)), [0xAB01_0294]);
        assert_eq!(one(|a| a.subs_x(20, 20, 1)), [0xEB01_0294]);
        assert_eq!(one(|a| a.adds_x_imm(22, 22, 10)), [0xB100_2AD6]);
        assert_eq!(one(|a| a.subs_x_imm(22, 22, 10)), [0xF100_2AD6]);
        assert_eq!(one(|a| a.neg_x(1, 2)), [0xCB02_03E1]);
        assert_eq!(one(|a| a.negs_x(1, 2)), [0xEB02_03E1]);
        assert_eq!(one(|a| a.neg_w(1, 2)), [0x4B02_03E1]);
        assert_eq!(one(|a| a.mvn_w(1, 2)), [0x2A22_03E1]);
        assert_eq!(one(|a| a.lsl_x_imm(1, 2, 32)), [0xD360_7C41]);
        assert_eq!(one(|a| a.lsr_x_imm(1, 2, 53)), [0xD375_FC41]);
        assert_eq!(one(|a| a.asr_x_imm(1, 2, 7)), [0x9347_FC41]);
        assert_eq!(one(|a| a.uxth(1, 2)), [0x5300_3C41]);
        assert_eq!(one(|a| a.ubfx_x(1, 2, 8, 24)), [0xD348_7C41]);
        assert_eq!(one(|a| a.sbfx_x(1, 2, 0, 24)), [0x9340_5C41]);
        assert_eq!(one(|a| a.csel_x(20, 1, 20, Cc::Mi)), [0x9A94_4034]);
        assert_eq!(one(|a| a.str_w_idx4(8, 24, 10)), [0xB82A_7B08]);
        assert_eq!(one(|a| a.ldr_x_idx8(0, 1, 2)), [0xF862_7820]);
        assert_eq!(one(|a| a.br(0)), [0xD61F_0000]);
        assert_eq!(
            one(|a| {
                let at = a.tbz_x(20, 63);
                a.patch(at, at + 2);
            }),
            [0xB6F8_0054]
        );
        assert_eq!(
            one(|a| {
                let at = a.tbnz_x(20, 55);
                a.patch(at, at + 2);
            }),
            [0xB7B8_0054]
        );
        assert_eq!(
            one(|a| {
                let at = a.tbz_x(20, 8);
                a.patch(at, at + 2);
            }),
            [0x3640_0054]
        );
    }
}

//! Minimal self-contained x86-64 machine code emitter for the DSP56300 JIT recompiler.
//!
//! Emits straight into a byte buffer without external assembler dependencies and stays 100% safe
//! Rust. Covers the instruction subset needed by the DSP56300 code generator.

/// x86-64 general-purpose register identifier (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Reg {
    /// Accumulator / return value (`RAX` / `EAX` / `AX` / `AL`).
    Rax = 0,
    /// Counter / 4th SysV arg / 1st Win64 arg (`RCX` / `ECX` / `CX` / `CL`).
    Rcx = 1,
    /// Data / 3rd SysV arg / 2nd Win64 arg (`RDX` / `EDX` / `DX` / `DL`).
    Rdx = 2,
    /// Base / callee-saved (`RBX` / `EBX` / `BX` / `BL`).
    Rbx = 3,
    /// Stack pointer (`RSP` / `ESP` / `SP` / `SPL`).
    Rsp = 4,
    /// Frame pointer / callee-saved (`RBP` / `EBP` / `BP` / `BPL`).
    Rbp = 5,
    /// Source index / 2nd SysV arg / callee-saved on Win64 (`RSI` / `ESI` / `SI` / `SIL`).
    Rsi = 6,
    /// Destination index / 1st SysV arg / callee-saved on Win64 (`RDI` / `EDI` / `DI` / `DIL`).
    Rdi = 7,
    /// Extended register 8 (`R8` / `R8D` / `R8W` / `R8B`).
    R8 = 8,
    /// Extended register 9 (`R9` / `R9D` / `R9W` / `R9B`).
    R9 = 9,
    /// Extended register 10 (`R10` / `R10D` / `R10W` / `R10B`).
    R10 = 10,
    /// Extended register 11 (`R11` / `R11D` / `R11W` / `R11B`).
    R11 = 11,
    /// Extended register 12 / callee-saved (`R12` / `R12D` / `R12W` / `R12B`).
    R12 = 12,
    /// Extended register 13 / callee-saved (`R13` / `R13D` / `R13W` / `R13B`).
    R13 = 13,
    /// Extended register 14 / callee-saved (`R14` / `R14D` / `R14W` / `R14B`).
    R14 = 14,
    /// Extended register 15 / callee-saved (`R15` / `R15D` / `R15W` / `R15B`).
    R15 = 15,
}

impl Reg {
    /// Low 3 bits of the register encoding (`0..=7`).
    #[inline]
    const fn lo(self) -> u8 {
        (self as u8) & 7
    }

    /// High bit of the register encoding (`0` for `RAX..RDI`, `1` for `R8..R15`).
    #[inline]
    const fn hi(self) -> u8 {
        (self as u8) >> 3
    }

    /// True if using this register as an 8-bit operand requires a REX prefix (`SPL..DIL`, `R8B..R15B`).
    #[inline]
    const fn byte_needs_rex(self) -> bool {
        (self as u8) >= 4
    }
}

/// x86-64 memory operand `[base + index * scale + disp]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mem {
    /// Base register.
    pub base: Reg,
    /// Optional `(index_register, scale)` pair where `scale` is `1`, `2`, `4`, or `8`.
    pub index: Option<(Reg, u8)>,
    /// Signed 32-bit byte displacement.
    pub disp: i32,
}

impl Mem {
    /// Constructs `[base + disp]`.
    #[inline]
    pub const fn disp(base: Reg, disp: i32) -> Self {
        Self { base, index: None, disp }
    }

    /// Constructs `[base + index * scale + disp]`.
    #[inline]
    pub const fn sib(base: Reg, index: Reg, scale: u8, disp: i32) -> Self {
        Self { base, index: Some((index, scale)), disp }
    }
}

/// x86-64 condition code nibble (low 4 bits of `0F 8x` / `0F 9x`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Cc {
    /// Overflow (`OF == 1`).
    O = 0x0,
    /// Below / carry (`CF == 1`).
    B = 0x2,
    /// Above or equal / not carry (`CF == 0`).
    Ae = 0x3,
    /// Equal / zero (`ZF == 1`).
    E = 0x4,
    /// Not equal / not zero (`ZF == 0`).
    Ne = 0x5,
    /// Above (`CF == 0 && ZF == 0`).
    A = 0x7,
    /// Sign / negative (`SF == 1`).
    S = 0x8,
    /// Not sign / non-negative (`SF == 0`).
    Ns = 0x9,
    /// Less (`SF != OF`).
    L = 0xC,
    /// Greater or equal (`SF == OF`).
    Ge = 0xD,
    /// Less or equal (`ZF == 1 || SF != OF`).
    Le = 0xE,
    /// Greater (`ZF == 0 && SF == OF`).
    G = 0xF,
}

/// ALU group opcode selector (bits 5:3 of `00..3F` and ModRM `/reg` of `80..83`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum AluOp {
    Add = 0,
    Or = 1,
    And = 4,
    Sub = 5,
    Xor = 6,
    Cmp = 7,
}

/// Shift/rotate ModRM `/reg` selector for `C1` / `D1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum ShiftOp {
    Shl = 4,
    Shr = 5,
    Sar = 7,
}

/// Byte buffer assembler for x86-64 machine code.
#[derive(Debug, Default)]
pub struct Asm {
    /// Emitted machine code bytes.
    code: Vec<u8>,
    /// Destination virtual address where `code[0]` will be copied in the RWX arena.
    base_addr: usize,
}

impl Asm {
    /// Creates an empty assembler with initial byte capacity.
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self { code: Vec::with_capacity(cap), base_addr: 0 }
    }

    /// Resets the byte buffer for a new block whose first byte will live at `base_addr`.
    pub fn reset(&mut self, base_addr: usize) {
        self.code.clear();
        self.base_addr = base_addr;
    }

    /// Current byte offset within the block being emitted.
    #[inline]
    pub fn pos(&self) -> usize {
        self.code.len()
    }

    /// Absolute runtime address corresponding to offset `off` within the current block.
    #[inline]
    pub fn abs_addr(&self, off: usize) -> usize {
        self.base_addr + off
    }

    /// Returns the emitted byte slice.
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.code
    }

    /// Patches a `rel32` displacement at `disp_off` to target local offset `target_off`.
    pub fn patch_rel32_local(&mut self, disp_off: usize, target_off: usize) {
        let rel = (target_off as isize) - ((disp_off + 4) as isize);
        let rel32 = i32::try_from(rel).expect("local x64 branch displacement overflow");
        self.code[disp_off..disp_off + 4].copy_from_slice(&rel32.to_le_bytes());
    }

    /// Computes a `rel32` from the end of a `rel32` field at `disp_off` to `target_abs`.
    #[inline]
    fn rel32_to_abs(&self, disp_off: usize, target_abs: usize) -> i32 {
        let next_ip = self.base_addr + disp_off + 4;
        let rel = (target_abs as isize) - (next_ip as isize);
        i32::try_from(rel).expect("x64 relative jump target out of +-2 GiB range")
    }

    #[inline]
    fn emit_u8(&mut self, b: u8) {
        self.code.push(b);
    }

    #[inline]
    fn emit_i16(&mut self, v: i16) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_u32(&mut self, v: u32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_i32(&mut self, v: i32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_u64(&mut self, v: u64) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_rex(&mut self, w: bool, r: u8, x: u8, b: u8, force: bool) {
        let bits = (u8::from(w) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1);
        if bits != 0 || force {
            self.emit_u8(0x40 | bits);
        }
    }

    #[inline]
    fn emit_rex_rr(&mut self, w: bool, reg: Reg, rm: Reg, force: bool) {
        self.emit_rex(w, reg.hi(), 0, rm.hi(), force);
    }

    #[inline]
    fn emit_rex_mem(&mut self, w: bool, reg_hi: u8, mem: Mem, force: bool) {
        let x = mem.index.map_or(0, |(idx, _)| idx.hi());
        self.emit_rex(w, reg_hi, x, mem.base.hi(), force);
    }

    #[inline]
    fn emit_modrm_rr(&mut self, reg_lo: u8, rm_lo: u8) {
        self.emit_u8(0xC0 | ((reg_lo & 7) << 3) | (rm_lo & 7));
    }

    fn emit_modrm_mem(&mut self, reg_lo: u8, mem: Mem) {
        let base_lo = mem.base.lo();
        let needs_sib = mem.index.is_some() || base_lo == 4;

        let (mod_bits, disp_len) = if mem.disp == 0 && base_lo != 5 {
            (0b00u8, 0u8)
        } else if i8::try_from(mem.disp).is_ok() {
            (0b01u8, 1u8)
        } else {
            (0b10u8, 4u8)
        };

        let rm_field = if needs_sib { 4 } else { base_lo };
        self.emit_u8((mod_bits << 6) | ((reg_lo & 7) << 3) | rm_field);

        if needs_sib {
            let sib = if let Some((idx, scale)) = mem.index {
                debug_assert_ne!(idx, Reg::Rsp, "RSP cannot be used as SIB index register");
                let ss = match scale {
                    1 => 0,
                    2 => 1,
                    4 => 2,
                    8 => 3,
                    _ => panic!("invalid x64 SIB scale: {scale}"),
                };
                (ss << 6) | (idx.lo() << 3) | base_lo
            } else {
                // index = 0b100 (none), base = RSP/R12
                (4 << 3) | base_lo
            };
            self.emit_u8(sib);
        }

        match disp_len {
            0 => {}
            1 => self.emit_u8((mem.disp as i8) as u8),
            4 => self.emit_i32(mem.disp),
            _ => unreachable!(),
        }
    }

    // ---- Stack & Return ----

    /// `push r64`
    pub fn push(&mut self, r: Reg) {
        self.emit_rex(false, 0, 0, r.hi(), false);
        self.emit_u8(0x50 + r.lo());
    }

    /// `pop r64`
    pub fn pop(&mut self, r: Reg) {
        self.emit_rex(false, 0, 0, r.hi(), false);
        self.emit_u8(0x58 + r.lo());
    }

    /// `ret`
    pub fn ret(&mut self) {
        self.emit_u8(0xC3);
    }

    // ---- Moves & Extensions ----

    /// `mov r64, r64`
    pub fn mov_rr64(&mut self, dst: Reg, src: Reg) {
        self.emit_rex_rr(true, src, dst, false);
        self.emit_u8(0x89);
        self.emit_modrm_rr(src.lo(), dst.lo());
    }

    /// `mov r32, r32` (zero-extends to 64 bits)
    pub fn mov_rr32(&mut self, dst: Reg, src: Reg) {
        self.emit_rex_rr(false, src, dst, false);
        self.emit_u8(0x89);
        self.emit_modrm_rr(src.lo(), dst.lo());
    }

    /// `mov r64, imm64`
    pub fn mov_ri64(&mut self, dst: Reg, imm: u64) {
        self.emit_rex(true, 0, 0, dst.hi(), false);
        self.emit_u8(0xB8 + dst.lo());
        self.emit_u64(imm);
    }

    /// `mov r32, imm32` (zero-extends to 64 bits)
    pub fn mov_ri32(&mut self, dst: Reg, imm: u32) {
        self.emit_rex(false, 0, 0, dst.hi(), false);
        self.emit_u8(0xB8 + dst.lo());
        self.emit_u32(imm);
    }

    /// `mov r64, [mem]`
    pub fn mov_rm64(&mut self, dst: Reg, mem: Mem) {
        self.emit_rex_mem(true, dst.hi(), mem, false);
        self.emit_u8(0x8B);
        self.emit_modrm_mem(dst.lo(), mem);
    }

    /// `mov r32, [mem]` (zero-extends to 64 bits)
    pub fn mov_rm32(&mut self, dst: Reg, mem: Mem) {
        self.emit_rex_mem(false, dst.hi(), mem, false);
        self.emit_u8(0x8B);
        self.emit_modrm_mem(dst.lo(), mem);
    }

    /// `mov [mem], r64`
    pub fn mov_mr64(&mut self, mem: Mem, src: Reg) {
        self.emit_rex_mem(true, src.hi(), mem, false);
        self.emit_u8(0x89);
        self.emit_modrm_mem(src.lo(), mem);
    }

    /// `mov [mem], r32`
    pub fn mov_mr32(&mut self, mem: Mem, src: Reg) {
        self.emit_rex_mem(false, src.hi(), mem, false);
        self.emit_u8(0x89);
        self.emit_modrm_mem(src.lo(), mem);
    }

    /// `mov qword [mem], sign_extend(imm32)`
    pub fn mov_mi64(&mut self, mem: Mem, imm: i32) {
        self.emit_rex_mem(true, 0, mem, false);
        self.emit_u8(0xC7);
        self.emit_modrm_mem(0, mem);
        self.emit_i32(imm);
    }

    /// `mov dword [mem], imm32`
    pub fn mov_mi32(&mut self, mem: Mem, imm: u32) {
        self.emit_rex_mem(false, 0, mem, false);
        self.emit_u8(0xC7);
        self.emit_modrm_mem(0, mem);
        self.emit_u32(imm);
    }

    /// `movzx r32, r8`
    pub fn movzx_r32_r8(&mut self, dst: Reg, src: Reg) {
        self.emit_rex_rr(false, dst, src, src.byte_needs_rex());
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_modrm_rr(dst.lo(), src.lo());
    }

    /// `movzx r32, r16`
    pub fn movzx_r32_r16(&mut self, dst: Reg, src: Reg) {
        self.emit_rex_rr(false, dst, src, false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB7);
        self.emit_modrm_rr(dst.lo(), src.lo());
    }

    /// `movzx r32, byte [mem]`
    pub fn movzx_r32_m8(&mut self, dst: Reg, mem: Mem) {
        self.emit_rex_mem(false, dst.hi(), mem, false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_modrm_mem(dst.lo(), mem);
    }

    /// `movzx r32, word [mem]`
    pub fn movzx_r32_m16(&mut self, dst: Reg, mem: Mem) {
        self.emit_rex_mem(false, dst.hi(), mem, false);
        self.emit_u8(0x0F);
        self.emit_u8(0xB7);
        self.emit_modrm_mem(dst.lo(), mem);
    }

    /// `movsxd r64, r32`
    pub fn movsxd(&mut self, dst: Reg, src: Reg) {
        self.emit_rex_rr(true, dst, src, false);
        self.emit_u8(0x63);
        self.emit_modrm_rr(dst.lo(), src.lo());
    }

    /// `lea r64, [mem]`
    pub fn lea(&mut self, dst: Reg, mem: Mem) {
        self.emit_rex_mem(true, dst.hi(), mem, false);
        self.emit_u8(0x8D);
        self.emit_modrm_mem(dst.lo(), mem);
    }

    // ---- ALU (add, or, and, sub, xor, cmp) ----

    fn alu_rr(&mut self, w: bool, op: AluOp, dst: Reg, src: Reg) {
        self.emit_rex_rr(w, src, dst, false);
        self.emit_u8(((op as u8) << 3) | 0x01);
        self.emit_modrm_rr(src.lo(), dst.lo());
    }

    fn alu_rm(&mut self, w: bool, op: AluOp, dst: Reg, mem: Mem) {
        self.emit_rex_mem(w, dst.hi(), mem, false);
        self.emit_u8(((op as u8) << 3) | 0x03);
        self.emit_modrm_mem(dst.lo(), mem);
    }

    fn alu_ri(&mut self, w: bool, op: AluOp, dst: Reg, imm: i32) {
        self.emit_rex(w, 0, 0, dst.hi(), false);
        if let Ok(imm8) = i8::try_from(imm) {
            self.emit_u8(0x83);
            self.emit_modrm_rr(op as u8, dst.lo());
            self.emit_u8(imm8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm_rr(op as u8, dst.lo());
            self.emit_i32(imm);
        }
    }

    fn alu_mi32(&mut self, op: AluOp, mem: Mem, imm: i32) {
        self.emit_rex_mem(false, 0, mem, false);
        if let Ok(imm8) = i8::try_from(imm) {
            self.emit_u8(0x83);
            self.emit_modrm_mem(op as u8, mem);
            self.emit_u8(imm8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm_mem(op as u8, mem);
            self.emit_i32(imm);
        }
    }

    /// `add r64, r64`
    pub fn add_rr64(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(true, AluOp::Add, dst, src);
    }
    /// `add r64, [mem]`
    pub fn add_rm64(&mut self, dst: Reg, mem: Mem) {
        self.alu_rm(true, AluOp::Add, dst, mem);
    }
    /// `add r32, [mem]`
    pub fn add_rm32(&mut self, dst: Reg, mem: Mem) {
        self.alu_rm(false, AluOp::Add, dst, mem);
    }
    /// `add r64, imm32`
    pub fn add_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(true, AluOp::Add, dst, imm);
    }
    /// `add r32, imm32`
    pub fn add_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(false, AluOp::Add, dst, imm);
    }

    /// `sub r64, r64`
    pub fn sub_rr64(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(true, AluOp::Sub, dst, src);
    }
    /// `sub r64, [mem]`
    pub fn sub_rm64(&mut self, dst: Reg, mem: Mem) {
        self.alu_rm(true, AluOp::Sub, dst, mem);
    }
    /// `sub r32, [mem]`
    pub fn sub_rm32(&mut self, dst: Reg, mem: Mem) {
        self.alu_rm(false, AluOp::Sub, dst, mem);
    }
    /// `sub r64, imm32`
    pub fn sub_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(true, AluOp::Sub, dst, imm);
    }
    /// `sub r32, imm32`
    pub fn sub_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(false, AluOp::Sub, dst, imm);
    }

    /// `and r64, r64`
    pub fn and_rr64(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(true, AluOp::And, dst, src);
    }
    /// `and r32, r32`
    pub fn and_rr32(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(false, AluOp::And, dst, src);
    }
    /// `and r32, imm32`
    pub fn and_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(false, AluOp::And, dst, imm);
    }
    /// `and dword [mem], imm32`
    pub fn and_mi32(&mut self, mem: Mem, imm: i32) {
        self.alu_mi32(AluOp::And, mem, imm);
    }

    /// `or r64, r64`
    pub fn or_rr64(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(true, AluOp::Or, dst, src);
    }
    /// `or r32, r32`
    pub fn or_rr32(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(false, AluOp::Or, dst, src);
    }
    /// `or r32, imm32`
    pub fn or_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(false, AluOp::Or, dst, imm);
    }
    /// `or dword [mem], imm32`
    pub fn or_mi32(&mut self, mem: Mem, imm: i32) {
        self.alu_mi32(AluOp::Or, mem, imm);
    }

    /// `xor r64, r64`
    pub fn xor_rr64(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(true, AluOp::Xor, dst, src);
    }
    /// `xor r32, r32`
    pub fn xor_rr32(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(false, AluOp::Xor, dst, src);
    }

    /// `cmp r64, r64`
    pub fn cmp_rr64(&mut self, a: Reg, b: Reg) {
        self.alu_rr(true, AluOp::Cmp, a, b);
    }
    /// `cmp r32, r32`
    pub fn cmp_rr32(&mut self, a: Reg, b: Reg) {
        self.alu_rr(false, AluOp::Cmp, a, b);
    }
    /// `cmp r64, imm32`
    pub fn cmp_ri64(&mut self, a: Reg, imm: i32) {
        self.alu_ri(true, AluOp::Cmp, a, imm);
    }
    /// `cmp r32, imm32`
    pub fn cmp_ri32(&mut self, a: Reg, imm: i32) {
        self.alu_ri(false, AluOp::Cmp, a, imm);
    }
    /// `cmp dword [mem], imm32`
    pub fn cmp_mi32(&mut self, mem: Mem, imm: i32) {
        self.alu_mi32(AluOp::Cmp, mem, imm);
    }
    /// `cmp word [mem], imm16`
    pub fn cmp_mi16(&mut self, mem: Mem, imm: i16) {
        self.emit_u8(0x66);
        self.emit_rex_mem(false, 0, mem, false);
        if let Ok(imm8) = i8::try_from(imm) {
            self.emit_u8(0x83);
            self.emit_modrm_mem(AluOp::Cmp as u8, mem);
            self.emit_u8(imm8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm_mem(AluOp::Cmp as u8, mem);
            self.emit_i16(imm);
        }
    }
    /// `cmp byte [mem], imm8`
    pub fn cmp_mi8(&mut self, mem: Mem, imm: u8) {
        self.emit_rex_mem(false, 0, mem, false);
        self.emit_u8(0x80);
        self.emit_modrm_mem(AluOp::Cmp as u8, mem);
        self.emit_u8(imm);
    }

    // ---- Test ----

    /// `test r64, r64`
    pub fn test_rr64(&mut self, a: Reg, b: Reg) {
        self.emit_rex_rr(true, b, a, false);
        self.emit_u8(0x85);
        self.emit_modrm_rr(b.lo(), a.lo());
    }

    /// `test r32, r32`
    pub fn test_rr32(&mut self, a: Reg, b: Reg) {
        self.emit_rex_rr(false, b, a, false);
        self.emit_u8(0x85);
        self.emit_modrm_rr(b.lo(), a.lo());
    }

    /// `test r8, r8`
    pub fn test_rr8(&mut self, a: Reg, b: Reg) {
        self.emit_rex_rr(false, b, a, a.byte_needs_rex() || b.byte_needs_rex());
        self.emit_u8(0x84);
        self.emit_modrm_rr(b.lo(), a.lo());
    }

    /// `test r32, imm32`
    pub fn test_ri32(&mut self, r: Reg, imm: u32) {
        self.emit_rex(false, 0, 0, r.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(0, r.lo());
        self.emit_u32(imm);
    }

    /// `test dword [mem], imm32`
    pub fn test_mi32(&mut self, mem: Mem, imm: u32) {
        self.emit_rex_mem(false, 0, mem, false);
        self.emit_u8(0xF7);
        self.emit_modrm_mem(0, mem);
        self.emit_u32(imm);
    }

    // ---- Unary & Multiply ----

    /// `inc r32`
    pub fn inc_r32(&mut self, r: Reg) {
        self.emit_rex(false, 0, 0, r.hi(), false);
        self.emit_u8(0xFF);
        self.emit_modrm_rr(0, r.lo());
    }

    /// `dec r32`
    pub fn dec_r32(&mut self, r: Reg) {
        self.emit_rex(false, 0, 0, r.hi(), false);
        self.emit_u8(0xFF);
        self.emit_modrm_rr(1, r.lo());
    }

    /// `dec qword [mem]`
    pub fn dec_m64(&mut self, mem: Mem) {
        self.emit_rex_mem(true, 0, mem, false);
        self.emit_u8(0xFF);
        self.emit_modrm_mem(1, mem);
    }

    /// `dec dword [mem]`
    pub fn dec_m32(&mut self, mem: Mem) {
        self.emit_rex_mem(false, 0, mem, false);
        self.emit_u8(0xFF);
        self.emit_modrm_mem(1, mem);
    }

    /// `neg r64`
    pub fn neg_r64(&mut self, r: Reg) {
        self.emit_rex(true, 0, 0, r.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(3, r.lo());
    }

    /// `neg r32`
    pub fn neg_r32(&mut self, r: Reg) {
        self.emit_rex(false, 0, 0, r.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(3, r.lo());
    }

    /// `not r32`
    pub fn not_r32(&mut self, r: Reg) {
        self.emit_rex(false, 0, 0, r.hi(), false);
        self.emit_u8(0xF7);
        self.emit_modrm_rr(2, r.lo());
    }

    /// `imul r64, r64`
    pub fn imul_rr64(&mut self, dst: Reg, src: Reg) {
        self.emit_rex_rr(true, dst, src, false);
        self.emit_u8(0x0F);
        self.emit_u8(0xAF);
        self.emit_modrm_rr(dst.lo(), src.lo());
    }

    // ---- Shifts & Bit Operations ----

    fn shift_ri(&mut self, w: bool, op: ShiftOp, dst: Reg, count: u8) {
        self.emit_rex(w, 0, 0, dst.hi(), false);
        if count == 1 {
            self.emit_u8(0xD1);
            self.emit_modrm_rr(op as u8, dst.lo());
        } else {
            self.emit_u8(0xC1);
            self.emit_modrm_rr(op as u8, dst.lo());
            self.emit_u8(count);
        }
    }

    /// `shl r64, imm8`
    pub fn shl_ri64(&mut self, dst: Reg, count: u8) {
        self.shift_ri(true, ShiftOp::Shl, dst, count);
    }
    /// `shl r32, imm8`
    pub fn shl_ri32(&mut self, dst: Reg, count: u8) {
        self.shift_ri(false, ShiftOp::Shl, dst, count);
    }
    /// `shr r64, imm8`
    pub fn shr_ri64(&mut self, dst: Reg, count: u8) {
        self.shift_ri(true, ShiftOp::Shr, dst, count);
    }
    /// `shr r32, imm8`
    pub fn shr_ri32(&mut self, dst: Reg, count: u8) {
        self.shift_ri(false, ShiftOp::Shr, dst, count);
    }
    /// `sar r64, imm8`
    pub fn sar_ri64(&mut self, dst: Reg, count: u8) {
        self.shift_ri(true, ShiftOp::Sar, dst, count);
    }
    /// `sar r32, imm8`
    pub fn sar_ri32(&mut self, dst: Reg, count: u8) {
        self.shift_ri(false, ShiftOp::Sar, dst, count);
    }

    /// `bt r64, imm8`
    pub fn bt_ri64(&mut self, dst: Reg, bit: u8) {
        self.emit_rex(true, 0, 0, dst.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBA);
        self.emit_modrm_rr(4, dst.lo());
        self.emit_u8(bit);
    }

    /// `bt r32, imm8`
    pub fn bt_ri32(&mut self, dst: Reg, bit: u8) {
        self.emit_rex(false, 0, 0, dst.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBA);
        self.emit_modrm_rr(4, dst.lo());
        self.emit_u8(bit);
    }

    /// `btr r64, imm8`
    pub fn btr_ri64(&mut self, dst: Reg, bit: u8) {
        self.emit_rex(true, 0, 0, dst.hi(), false);
        self.emit_u8(0x0F);
        self.emit_u8(0xBA);
        self.emit_modrm_rr(6, dst.lo());
        self.emit_u8(bit);
    }

    // ---- Conditional Set & Move ----

    /// `setcc r8`
    pub fn setcc(&mut self, cc: Cc, dst: Reg) {
        self.emit_rex(false, 0, 0, dst.hi(), dst.byte_needs_rex());
        self.emit_u8(0x0F);
        self.emit_u8(0x90 | (cc as u8));
        self.emit_modrm_rr(0, dst.lo());
    }

    /// `cmovs r64, r64`
    pub fn cmovs_rr64(&mut self, dst: Reg, src: Reg) {
        self.emit_rex_rr(true, dst, src, false);
        self.emit_u8(0x0F);
        self.emit_u8(0x48);
        self.emit_modrm_rr(dst.lo(), src.lo());
    }

    // ---- Control Flow ----

    /// `jmp rel32` with placeholder displacement `0`; returns offset of the 4-byte `rel32`.
    pub fn jmp_rel32_placeholder(&mut self) -> usize {
        self.emit_u8(0xE9);
        let disp_off = self.pos();
        self.emit_i32(0);
        disp_off
    }

    /// `jmp rel32` targeting an absolute runtime address within +-2 GiB of `base_addr`.
    pub fn jmp_abs(&mut self, target_abs: usize) {
        self.emit_u8(0xE9);
        let disp_off = self.pos();
        let rel = self.rel32_to_abs(disp_off, target_abs);
        self.emit_i32(rel);
    }

    /// `jcc rel32` with placeholder displacement `0`; returns offset of the 4-byte `rel32`.
    pub fn jcc_rel32_placeholder(&mut self, cc: Cc) -> usize {
        self.emit_u8(0x0F);
        self.emit_u8(0x80 | (cc as u8));
        let disp_off = self.pos();
        self.emit_i32(0);
        disp_off
    }

    /// `jcc rel32` targeting a local offset already emitted earlier in the block.
    pub fn jcc_local(&mut self, cc: Cc, target_off: usize) {
        let disp_off = self.jcc_rel32_placeholder(cc);
        self.patch_rel32_local(disp_off, target_off);
    }

    /// `jcc rel32` targeting an absolute runtime address within +-2 GiB of `base_addr`.
    pub fn jcc_abs(&mut self, cc: Cc, target_abs: usize) {
        self.emit_u8(0x0F);
        self.emit_u8(0x80 | (cc as u8));
        let disp_off = self.pos();
        let rel = self.rel32_to_abs(disp_off, target_abs);
        self.emit_i32(rel);
    }

    /// `jmp r64`
    pub fn jmp_r64(&mut self, r: Reg) {
        self.emit_rex(false, 0, 0, r.hi(), false);
        self.emit_u8(0xFF);
        self.emit_modrm_rr(4, r.lo());
    }

    /// `call r64`
    pub fn call_r64(&mut self, r: Reg) {
        self.emit_rex(false, 0, 0, r.hi(), false);
        self.emit_u8(0xFF);
        self.emit_modrm_rr(2, r.lo());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_rex_sib_and_byte_registers_accurately() {
        let mut a = Asm::with_capacity(128);
        // seto sil -> REX(0x40) 0F 90 C6
        a.setcc(Cc::O, Reg::Rsi);
        assert_eq!(a.bytes(), &[0x40, 0x0F, 0x90, 0xC6]);

        // movzx esi, sil -> REX(0x40) 0F B6 F6
        a.reset(0);
        a.movzx_r32_r8(Reg::Rsi, Reg::Rsi);
        assert_eq!(a.bytes(), &[0x40, 0x0F, 0xB6, 0xF6]);

        // mov r12, [rsp + 32] -> 4C 8B 64 24 20
        a.reset(0);
        a.mov_rm64(Reg::R12, Mem::disp(Reg::Rsp, 32));
        assert_eq!(a.bytes(), &[0x4C, 0x8B, 0x64, 0x24, 0x20]);

        // mov eax, [r13 + 0] -> 41 8B 45 00 (disp8=0 required for R13/RBP)
        a.reset(0);
        a.mov_rm32(Reg::Rax, Mem::disp(Reg::R13, 0));
        assert_eq!(a.bytes(), &[0x41, 0x8B, 0x45, 0x00]);

        // cmp word [rbx + 0x100], -1 -> 66 83 BB 00 01 00 00 FF
        a.reset(0);
        a.cmp_mi16(Mem::disp(Reg::Rbx, 0x100), -1);
        assert_eq!(a.bytes(), &[0x66, 0x83, 0xBB, 0x00, 0x01, 0x00, 0x00, 0xFF]);

        // lea rcx, [r15 + rax*4 + 0x20] -> 49 8D 4C 87 20
        a.reset(0);
        a.lea(Reg::Rcx, Mem::sib(Reg::R15, Reg::Rax, 4, 0x20));
        assert_eq!(a.bytes(), &[0x49, 0x8D, 0x4C, 0x87, 0x20]);

        // btr r12, 8 -> 49 0F BA F4 08
        a.reset(0);
        a.btr_ri64(Reg::R12, 8);
        assert_eq!(a.bytes(), &[0x49, 0x0F, 0xBA, 0xF4, 0x08]);

        // imul rax, rdx -> 48 0F AF C2
        a.reset(0);
        a.imul_rr64(Reg::Rax, Reg::Rdx);
        assert_eq!(a.bytes(), &[0x48, 0x0F, 0xAF, 0xC2]);

        // cmovs r12, rcx -> 4C 0F 48 E1
        a.reset(0);
        a.cmovs_rr64(Reg::R12, Reg::Rcx);
        assert_eq!(a.bytes(), &[0x4C, 0x0F, 0x48, 0xE1]);

        // movsxd rax, eax -> 48 63 C0
        a.reset(0);
        a.movsxd(Reg::Rax, Reg::Rax);
        assert_eq!(a.bytes(), &[0x48, 0x63, 0xC0]);
    }
}

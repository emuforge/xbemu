//! The backend-neutral conformance cases run on the interpreter.

use std::sync::Arc;

use xb_cpu::Cpu;
use xb_mem::Ram;
use xb_types::mem::PhysMem;

use crate::InterpCpu;

/// Runs every contract case on a CPU that compiles a block to host code
/// once it has run `hot_after` times (where the host has a code generator);
/// 0 never compiles.
fn contract_cases(hot_after: u32) {
    let mut failed = Vec::new();
    for case in xb_cpu_kvm::testing::cases() {
        let ram = Ram::new(xb_cpu_kvm::testing::RAM_SIZE).unwrap();
        let mut cpu = InterpCpu::new(ram.clone());
        cpu.cache.hot_after = hot_after;
        let phys: Arc<dyn PhysMem> = Arc::new(ram);
        if let Err(e) = xb_cpu_kvm::testing::run_case(case, &mut cpu, phys) {
            failed.push(format!("{}: {e}", case.name));
        }
    }
    assert!(failed.is_empty(), "{} failed:\n{}", failed.len(), failed.join("\n"));
}

#[test]
fn every_contract_case_passes() {
    contract_cases(0);
}

#[test]
fn every_contract_case_passes_with_every_block_compiled() {
    contract_cases(1);
}

/// Runs every instruction snippet; see [`contract_cases`] for `hot_after`.
fn snippets(hot_after: u32) {
    use xb_cpu_x64::testing as t;
    let mut failed = Vec::new();
    for s in t::snippets() {
        let ram = Ram::new(t::RAM_SIZE).unwrap();
        let mut cpu = InterpCpu::new(ram.clone());
        cpu.cache.hot_after = hot_after;
        t::map_machine(&mut cpu);
        // The snippets work on a byte view of RAM: load into one, copy it
        // in, run, copy it back out and check.
        let mut view = vec![0u8; t::RAM_SIZE as usize];
        s.load(&mut cpu, &mut view);
        ram.write(0, &view);
        let mut ctx = s.context();
        let exit = cpu.run(&mut ctx, &mut t::NoBus, xb_cpu::RunFlags::default());
        ram.read(0, &mut view);
        if let Err(e) = s.check(&exit, &ctx, &view) {
            failed.push(e);
        }
    }
    assert!(failed.is_empty(), "{} failed:\n{}", failed.len(), failed.join("\n"));
}

#[test]
fn every_instruction_snippet_passes() {
    snippets(0);
}

#[test]
fn every_instruction_snippet_passes_with_every_block_compiled() {
    snippets(1);
}

#[test]
fn pentium3_rcp_and_rsqrt_tables_handle_special_and_normal_values() {
    use crate::p3_approx;
    // Key Pentium III exact values (distinguishing Pentium III from Ryzen/exact).
    assert_eq!(p3_approx::rcp(3.0f32.to_bits()), 0x3EAA_A000);
    assert_eq!(p3_approx::rcp(0x0000_0000), 0x7F80_0000); // +0 -> +inf
    assert_eq!(p3_approx::rcp(0x8000_0000), 0xFF80_0000); // -0 -> -inf
    assert_eq!(p3_approx::rcp(0x0000_0001), 0x7F80_0000); // +denorm -> +inf
    assert_eq!(p3_approx::rcp(0x807F_FFFF), 0xFF80_0000); // -denorm -> -inf
    assert_eq!(p3_approx::rcp(0x7F80_0000), 0x0000_0000); // +inf -> +0
    assert_eq!(p3_approx::rcp(0xFF80_0000), 0x8000_0000); // -inf -> -0
    assert_eq!(p3_approx::rcp(0x7E80_0000), 0x0000_0000); // underflow -> +0
    assert_eq!(p3_approx::rcp(0xFE80_0000), 0x8000_0000); // underflow -> -0
    assert_eq!(p3_approx::rcp(0x7E7F_FFFF) & 0x7F80_0000, 0x0080_0000); // min normal
    assert_eq!(p3_approx::rcp(0x7F80_0001), 0x7FC0_0001); // sNaN -> quieted
    assert_eq!(p3_approx::rcp(0xFF80_0005), 0xFFC0_0005); // -sNaN -> quieted

    assert_eq!(p3_approx::rsqrt(1.0f32.to_bits()), 0x3F7F_F000);
    assert_eq!(p3_approx::rsqrt(2.0f32.to_bits()), 0x3F34_F800);
    assert_eq!(p3_approx::rsqrt(0x0000_0000), 0x7F80_0000); // +0 -> +inf
    assert_eq!(p3_approx::rsqrt(0x8000_0000), 0xFF80_0000); // -0 -> -inf
    assert_eq!(p3_approx::rsqrt(0x0000_0001), 0x7F80_0000); // +denorm -> +inf
    assert_eq!(p3_approx::rsqrt(0x807F_FFFF), 0xFF80_0000); // -denorm -> -inf
    assert_eq!(p3_approx::rsqrt(0x7F80_0000), 0x0000_0000); // +inf -> +0
    assert_eq!(p3_approx::rsqrt(0xFF80_0000), 0xFFC0_0000); // -inf -> default NaN
    assert_eq!(p3_approx::rsqrt(0xBF80_0000), 0xFFC0_0000); // -1.0 -> default NaN
    assert_eq!(p3_approx::rsqrt(0x7F80_0001), 0x7FC0_0001); // +sNaN -> quieted
    assert_eq!(p3_approx::rsqrt(0xFF80_0005), 0xFFC0_0005); // -sNaN -> quieted
}

#[test]
fn x87_8087_and_287_nops_execute_without_changing_state() {
    use xb_cpu::{Access, Context, Exit, Mapper, RunFlags};
    const CODE: u32 = 0x0001_0000;
    const TRAP: u32 = 0x0002_0000;
    let ram = Ram::new(1 << 20).unwrap();
    // fld1; fneni; fndisi; fnsetpm; feni; fdisi; fsetpm; jmp TRAP
    let mut code = vec![
        0xD9, 0xE8, // fld1
        0xDB, 0xE0, // fneni
        0xDB, 0xE1, // fndisi
        0xDB, 0xE4, // fnsetpm
        0x9B, 0xDB, 0xE0, // feni
        0x9B, 0xDB, 0xE1, // fdisi
        0x9B, 0xDB, 0xE4, // fsetpm
        0xE9,
    ];
    let rel = TRAP.wrapping_sub(CODE + code.len() as u32 + 4);
    code.extend_from_slice(&rel.to_le_bytes());
    ram.write(CODE, &code);
    let mut cpu = InterpCpu::new(ram);
    cpu.map(CODE, CODE, 0x1000, Access::ReadWrite);
    cpu.set_trap_range(TRAP, 0x1000);
    let mut ctx = Context::default();
    ctx.regs.eip = CODE;
    ctx.regs.eflags = 0x202;
    let exit = cpu.run(&mut ctx, &mut xb_cpu_x64::testing::NoBus, RunFlags::default());
    assert_eq!(exit, Exit::Trap);
    assert_eq!(ctx.regs.eip, TRAP);
    // Top of stack holds 1.0 (TOP = 7 -> FSW bits 13:11 = 7 = 0x3800).
    let fsw = u16::from_le_bytes([ctx.fx.0[2], ctx.fx.0[3]]);
    assert_eq!(fsw, 0x3800);
}

mod compiled {
    //! Host code against the interpreter, one instruction at a time.

    use xb_cpu::{Access, Context, Cpu, Exit, Mapper, RunFlags};
    use xb_mem::Ram;

    use crate::InterpCpu;
    use crate::fast::tests::{FORMS, GENERAL_FORMS, random_fx};

    const CODE: u32 = 0x0001_0000;
    /// Where the instruction under test sits: near the end of its page, so
    /// little runs after it.
    const AT: u32 = CODE + 0xFC0;
    const DATA: u32 = 0x0010_0000;
    const STACK: u32 = 0x0020_0000;
    /// A page the guest may only read.
    const READ_ONLY: u32 = 0x0040_0000;
    /// Nothing is mapped here.
    const UNMAPPED: u32 = 0x0030_0000;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as u32
        }
    }

    struct State {
        gpr: [u32; 8],
        eflags: u32,
        data: Vec<u8>,
        stack: Vec<u8>,
        fx: [u8; 512],
    }

    type Outcome = (Exit, [u32; 8], u32, u32, Vec<u8>, Vec<u8>, Vec<u8>);

    /// Runs the instruction `bytes` from `st` until the CPU leaves the code
    /// page: the page is filled with NOPs, with a jump into the trap range
    /// (everything above the page) at its end and before the instruction;
    /// everything below the page is unmapped. `hot_after` is 0 to interpret
    /// only.
    fn run(bytes: &[u8], st: &State, hot_after: u32) -> (Outcome, Option<u64>) {
        let ram = Ram::new(8 << 20).unwrap();
        let mut page = vec![0x90u8; 0x1000];
        let at = (AT - CODE) as usize;
        page[at..at + bytes.len()].copy_from_slice(bytes);
        // mov edx, 0x11111111 right after: a jump over it (the forms'
        // short jumps go 5 bytes ahead) leaves EDX as it was, so taken and
        // not taken end differently.
        let after = at + bytes.len();
        page[after] = 0xBA;
        page[after + 1..after + 5].copy_from_slice(&0x1111_1111u32.to_le_bytes());
        // jmp 0x20000 as the page's last instruction, and another just
        // before the instruction under test: a backward jump must not slide
        // back into it and loop.
        for end in [0x1000usize, at] {
            page[end - 5] = 0xE9;
            let rel = 0x2_0000 - (CODE + end as u32);
            page[end - 4..end].copy_from_slice(&rel.to_le_bytes());
        }
        ram.write(CODE, &page);
        ram.write(DATA, &st.data);
        ram.write(STACK, &st.stack);
        ram.write(READ_ONLY, &st.data);
        let mut cpu = InterpCpu::new(ram.clone());
        cpu.cache.hot_after = hot_after;
        cpu.map(CODE, CODE, 0x1000, Access::ReadWrite);
        cpu.map(DATA, DATA, 0x1000, Access::ReadWrite);
        cpu.map(STACK, STACK, 0x2000, Access::ReadWrite);
        cpu.map(READ_ONLY, READ_ONLY, 0x1000, Access::Read);
        cpu.set_trap_range(CODE + 0x1000, 0xFFFE_F000);
        let mut ctx = Context::default();
        ctx.regs.gpr = st.gpr;
        ctx.regs.eip = AT;
        ctx.regs.eflags = st.eflags;
        ctx.regs.fs_base = DATA;
        ctx.fx.0 = st.fx;
        let exit = cpu.run(&mut ctx, &mut xb_cpu_x64::testing::NoBus, RunFlags::default());
        let outcome = (
            exit,
            ctx.regs.gpr,
            ctx.regs.eip,
            ctx.regs.eflags,
            ram.read_vec(DATA, 0x1000).unwrap(),
            ram.read_vec(STACK, 0x2000).unwrap(),
            ctx.fx.0.to_vec(),
        );
        (outcome, cpu.jit.native_runs())
    }

    /// A compare, test or arithmetic instruction and a conditional jump on
    /// its flags, which host code tests without the interpreter: every
    /// condition, with operands at the boundaries of each flag.
    #[test]
    fn a_jump_on_the_flags_of_the_instruction_before_goes_where_the_interpreter_goes() {
        let mut rng = Rng(0xF1A6);
        const EDGES: [u32; 7] = [0, 1, 2, 0x7FFF_FFFF, 0x8000_0000, 0x8000_0001, 0xFFFF_FFFF];
        // cmp eax,ecx; test eax,ecx; sub eax,ecx; and eax,ecx; add eax,ecx;
        // cmp eax,5; cmp eax,[ebx]
        let firsts: [&[u8]; 7] = [
            &[0x3B, 0xC1],
            &[0x85, 0xC1],
            &[0x2B, 0xC1],
            &[0x23, 0xC1],
            &[0x03, 0xC1],
            &[0x83, 0xF8, 0x05],
            &[0x3B, 0x03],
        ];
        for first in firsts {
            for cc in 0..16u8 {
                let mut bytes = first.to_vec();
                bytes.extend_from_slice(&[0x70 + cc, 0x05]);
                for round in 0..60 {
                    let mut gpr: [u32; 8] = std::array::from_fn(|_| rng.next());
                    let pick = |r: u32| EDGES[(r % 7) as usize];
                    if round % 3 != 0 {
                        gpr[0] = pick(rng.next());
                        gpr[1] = pick(rng.next());
                    }
                    if round % 5 == 0 {
                        gpr[1] = gpr[0];
                    }
                    gpr[3] = DATA + (rng.next() & 0x7F0);
                    gpr[4] = STACK + 0x1000;
                    let mut data: Vec<u8> = (0..0x1000).map(|_| rng.next() as u8).collect();
                    if round % 4 == 0 {
                        // [ebx] equal to eax, for the memory compare.
                        let at = (gpr[3] - DATA) as usize;
                        data[at..at + 4].copy_from_slice(&gpr[0].to_le_bytes());
                    }
                    let st = State {
                        gpr,
                        eflags: 0x2 | (rng.next() & 0x8D5),
                        data,
                        stack: vec![0; 0x2000],
                        fx: xb_cpu::FxState::new().0,
                    };
                    let (want, _) = run(&bytes, &st, 0);
                    let (got, _) = run(&bytes, &st, 1);
                    assert!(
                        want == got,
                        "{bytes:02x?} with eax {:#x} ecx {:#x}: interpreted ends at {:#x} flags {:#x}, compiled at {:#x} flags {:#x}",
                        gpr[0],
                        gpr[1],
                        want.2,
                        want.3,
                        got.2,
                        got.3
                    );
                }
            }
        }
    }

    /// A call whose return address lands on the code of a block that is
    /// compiled and linked already: that block must run as the bytes now
    /// are, not as they were (generated code must not go on to it before
    /// the run loop has dropped it).
    #[test]
    fn a_call_that_overwrites_the_next_block_runs_the_new_bytes() {
        // mov ecx,2; L: call F; F: dec ecx; mov esp,F+4; jnz L
        let f = AT + 10;
        let mut bytes =
            vec![0xB9, 0x02, 0x00, 0x00, 0x00, 0xE8, 0x00, 0x00, 0x00, 0x00, 0x49, 0xBC];
        bytes.extend_from_slice(&(f + 4).to_le_bytes());
        bytes.extend_from_slice(&[0x75, 0xF3]);
        let st = State {
            gpr: [0, 0, 0, DATA, STACK + 0x1000, 0, 0, 0],
            eflags: 0x2,
            data: vec![0; 0x1000],
            stack: vec![0; 0x2000],
            fx: xb_cpu::FxState::new().0,
        };
        let (want, _) = run(&bytes, &st, 0);
        let (got, _) = run(&bytes, &st, 1);
        assert!(
            want == got,
            "interpreted {:?} {:08x?} eip {:#x}, compiled {:?} {:08x?} eip {:#x}",
            want.0,
            want.1,
            want.2,
            got.0,
            got.1,
            got.2
        );
    }

    /// A single's bits for SSE tests: NaNs quiet and signalling, either
    /// infinity, zeros, denormals and ordinary values.
    fn sse_value(rng: &mut Rng) -> u32 {
        let sign = rng.next() & 0x8000_0000;
        sign | match rng.next() % 9 {
            0 => 0x7FC0_0000 | (rng.next() & 0x003F_FFFF),
            1 => 0x7F80_0001 | (rng.next() & 0x001F_FFFF),
            2 => 0x7F80_0000,
            3 => 0,
            4 => 1 + (rng.next() & 0x007F_FFFE),
            // Just above the denormals, where products and differences fall below.
            5 => 0x0080_0000 | (rng.next() & 0x00FF_FFFF),
            6 => 0x3F80_0000 | (rng.next() & 0x007F_FFFF),
            _ => rng.next() & 0x7F7F_FFFF,
        }
    }

    /// The SSE forms host code makes, from XMM registers and memory full
    /// of special values, with MXCSR's FTZ on and off, and memory operands
    /// that are misaligned, cross a page or cannot be written.
    #[test]
    fn sse_forms_leave_what_the_interpreter_leaves() {
        let mut rng = Rng(0x55E5);
        let forms: &[&[u8]] = &[
            &[0x0F, 0x28, 0xC1],       // movaps xmm0,xmm1
            &[0x0F, 0x28, 0x03],       // movaps xmm0,[ebx]
            &[0x0F, 0x10, 0x03],       // movups xmm0,[ebx]
            &[0x0F, 0x29, 0x0B],       // movaps [ebx],xmm1
            &[0x0F, 0x29, 0xC8],       // movaps xmm0,xmm1 (29 form)
            &[0x0F, 0x11, 0x0B],       // movups [ebx],xmm1
            &[0x0F, 0x2B, 0x0B],       // movntps [ebx],xmm1
            &[0xF3, 0x0F, 0x10, 0xC1], // movss xmm0,xmm1
            &[0xF3, 0x0F, 0x10, 0x03], // movss xmm0,[ebx]
            &[0xF3, 0x0F, 0x11, 0x0B], // movss [ebx],xmm1
            &[0xF3, 0x0F, 0x11, 0xC8], // movss xmm0,xmm1 (11 form)
            &[0x0F, 0x12, 0x03],       // movlps xmm0,[ebx]
            &[0x0F, 0x16, 0x03],       // movhps xmm0,[ebx]
            &[0x0F, 0x13, 0x0B],       // movlps [ebx],xmm1
            &[0x0F, 0x17, 0x0B],       // movhps [ebx],xmm1
            &[0x0F, 0xC6, 0xC1, 0x1B], // shufps xmm0,xmm1,0x1b
            &[0x0F, 0xC6, 0xC0, 0xE4], // shufps xmm0,xmm0,0xe4
            &[0x0F, 0xC6, 0x03, 0x8D], // shufps xmm0,[ebx],0x8d
            &[0x0F, 0x58, 0xC1],       // addps xmm0,xmm1
            &[0x0F, 0x58, 0x03],       // addps xmm0,[ebx]
            &[0x0F, 0x5C, 0xC1],       // subps xmm0,xmm1
            &[0x0F, 0x59, 0xC1],       // mulps xmm0,xmm1
            &[0x0F, 0x59, 0x03],       // mulps xmm0,[ebx]
            &[0x0F, 0x5E, 0xC1],       // divps xmm0,xmm1
            &[0xF3, 0x0F, 0x58, 0xC1], // addss xmm0,xmm1
            &[0xF3, 0x0F, 0x59, 0x03], // mulss xmm0,[ebx]
            &[0xF3, 0x0F, 0x5C, 0xC1], // subss xmm0,xmm1
            &[0xF3, 0x0F, 0x5E, 0x03], // divss xmm0,[ebx]
            &[0x0F, 0x54, 0xC1],       // andps xmm0,xmm1
            &[0x0F, 0x55, 0x03],       // andnps xmm0,[ebx]
            &[0x0F, 0x56, 0xC1],       // orps xmm0,xmm1
            &[0x0F, 0x57, 0xC0],       // xorps xmm0,xmm0
            &[0x0F, 0x14, 0xC1],       // unpcklps xmm0,xmm1
            &[0x0F, 0x15, 0x03],       // unpckhps xmm0,[ebx]
            // Two in a row, the second reading the first's result.
            &[0x0F, 0x59, 0xC1, 0x0F, 0x58, 0xC0],
        ];
        for bytes in forms {
            for round in 0..300 {
                let mut gpr: [u32; 8] = std::array::from_fn(|_| rng.next());
                gpr[3] = match round % 10 {
                    6 => DATA + (rng.next() & 0x7F0) + 4 * (1 + (rng.next() % 3)),
                    7 => DATA + 0xFF8 + (rng.next() & 7),
                    8 => READ_ONLY + (rng.next() & 0x7F0),
                    9 => UNMAPPED + (rng.next() & 0x7F0),
                    _ => DATA + (rng.next() & 0x7F0),
                };
                gpr[4] = STACK + 0x1000;
                let mut fx = xb_cpu::FxState::new().0;
                let mxcsr: u32 = 0x1F80 | if round % 3 == 0 { 0x8000 } else { 0 };
                fx[24..28].copy_from_slice(&mxcsr.to_le_bytes());
                for k in 0..32 {
                    let at = 160 + 4 * k;
                    fx[at..at + 4].copy_from_slice(&sse_value(&mut rng).to_le_bytes());
                }
                let mut data = Vec::with_capacity(0x1000);
                for _ in 0..0x400 {
                    data.extend_from_slice(&sse_value(&mut rng).to_le_bytes());
                }
                let st = State { gpr, eflags: 0x2, data, stack: vec![0; 0x2000], fx };
                let (want, _) = run(bytes, &st, 0);
                let (got, _) = run(bytes, &st, 1);
                let diff: Vec<(usize, u8, u8)> = (0..512)
                    .filter(|&k| want.6[k] != got.6[k])
                    .map(|k| (k, want.6[k], got.6[k]))
                    .collect();
                assert!(
                    want == got,
                    "{bytes:02x?} ebx {:#x} mxcsr {mxcsr:#x}: interpreted {:?} eip {:#x}, compiled {:?} eip {:#x}; fx (offset, interpreted, compiled) {diff:02x?}",
                    gpr[3],
                    want.0,
                    want.2,
                    got.0,
                    got.2
                );
            }
        }
    }

    /// `MOVS` and `STOS` of each size, with and without `REP`, from
    /// pointers into RAM: copies that overlap either way, counts beyond
    /// what generated code runs at once, the direction flag set, and runs
    /// that reach the end of a mapped page and fault part way through.
    #[test]
    fn string_moves_and_stores_leave_what_the_interpreter_leaves() {
        let mut rng = Rng(0x5751);
        let forms: [&[u8]; 9] = [
            &[0xA4],             // movsb
            &[0xA5],             // movsd
            &[0x66, 0xA5],       // movsw
            &[0xF3, 0xA5],       // rep movsd
            &[0xF3, 0xA4],       // rep movsb
            &[0x66, 0xF3, 0xA5], // rep movsw
            &[0xAB],             // stosd
            &[0xF3, 0xAB],       // rep stosd
            &[0xF3, 0xAA],       // rep stosb
        ];
        for bytes in forms {
            for round in 0..200 {
                let mut gpr: [u32; 8] = std::array::from_fn(|_| rng.next());
                gpr[1] = match round % 5 {
                    0 => 0,
                    1 => 1 + (rng.next() & 3),
                    2 => 60 + (rng.next() & 15),
                    _ => rng.next() & 0x1FF,
                };
                gpr[4] = STACK + 0x1000;
                let src = DATA + (rng.next() & 0xFFC);
                gpr[6] = src;
                gpr[7] = match round % 4 {
                    // Overlapping the source, ahead of it or behind.
                    0 => src.wrapping_add(4 + (rng.next() & 0x1C)),
                    1 => src.wrapping_sub(4 + (rng.next() & 0x1C)),
                    2 => STACK + (rng.next() & 0x1FFC),
                    _ => READ_ONLY + (rng.next() & 0xFFC),
                };
                // The direction flag in some rounds.
                let df = if round % 7 == 3 { 0x400 } else { 0 };
                let st = State {
                    gpr,
                    eflags: 0x2 | df | (rng.next() & 0x8D5),
                    data: (0..0x1000).map(|_| rng.next() as u8).collect(),
                    stack: (0..0x2000).map(|_| rng.next() as u8).collect(),
                    fx: xb_cpu::FxState::new().0,
                };
                let (want, _) = run(bytes, &st, 0);
                let (got, _) = run(bytes, &st, 1);
                assert!(
                    want == got,
                    "{bytes:02x?} from {gpr:08x?} flags {:#x}:\n interpreted {:?} {:08x?} eip {:#x}\n compiled    {:?} {:08x?} eip {:#x}",
                    st.eflags,
                    want.0,
                    want.1,
                    want.2,
                    got.0,
                    got.1,
                    got.2
                );
            }
        }
    }

    #[test]
    fn host_code_leaves_what_the_interpreter_leaves() {
        let mut rng = Rng(0xC0DE);
        let mut native = Some(0);
        for bytes in FORMS.iter().chain(GENERAL_FORMS) {
            for round in 0..120 {
                let mut gpr: [u32; 8] = std::array::from_fn(|_| rng.next());
                gpr[1] &= 0xFF;
                // Mostly good pointers; some rounds fault on a load, a
                // store or the stack.
                gpr[3] = match round % 12 {
                    // The last bytes of the page: an access that crosses
                    // into the next one, which is not mapped.
                    7 => DATA + 0xFFD + (rng.next() & 3),
                    8 => DATA + 0xFF0 + (rng.next() & 0xC),
                    9 => UNMAPPED + (rng.next() & 0x7F0),
                    10 => READ_ONLY + (rng.next() & 0x7F0),
                    _ => DATA + (rng.next() & 0x7F0),
                };
                gpr[4] = match round % 12 {
                    11 => UNMAPPED + 0x800,
                    _ => STACK + 0x1000 + (rng.next() & 0x3FC),
                };
                let st = State {
                    gpr,
                    eflags: 0x2 | (rng.next() & 0x8D5),
                    data: (0..0x1000).map(|_| rng.next() as u8).collect(),
                    stack: (0..0x2000).map(|_| rng.next() as u8).collect(),
                    fx: random_fx(&mut || rng.next()),
                };
                let (want, _) = run(bytes, &st, 0);
                let (got, runs) = run(bytes, &st, 1);
                // The bytes of the FXSAVE image that differ, by offset.
                let fx: Vec<(usize, u8, u8)> = (0..512)
                    .filter(|&k| want.6[k] != got.6[k])
                    .map(|k| (k, want.6[k], got.6[k]))
                    .collect();
                assert!(
                    want == got,
                    "{bytes:02x?} from {gpr:08x?} flags {:#x} fx in {:02x?}:\n interpreted {:?} {:08x?} eip {:#x} flags {:#x}\n compiled    {:?} {:08x?} eip {:#x} flags {:#x}\n fx (offset, interpreted, compiled) {fx:02x?}",
                    st.eflags,
                    &st.fx[..160],
                    want.0,
                    want.1,
                    want.2,
                    want.3,
                    got.0,
                    got.1,
                    got.2,
                    got.3
                );
                native = native.zip(runs).map(|(n, r)| n + r);
            }
        }
        match native {
            Some(n) => assert!(n > 0, "no block ran as host code"),
            None => println!("note: this host has no code generator; both runs were interpreted"),
        }
    }

    /// Direct block chaining must unpatch cleanly when a target block is
    /// modified (SMC), remapped via `Mapper::map`, or placed inside a new
    /// trap range.
    #[test]
    fn direct_chaining_unpatches_on_smc_remap_and_trap_change() {
        let ram = Ram::new(8 << 20).unwrap();
        let mut cpu = InterpCpu::new(ram.clone());
        cpu.cache.hot_after = 1;
        cpu.map(CODE, CODE, 0x3000, Access::ReadWrite);
        cpu.set_trap_range(CODE + 0x3000, 0x1000);

        // Page 0 (CODE + 0x0000): loop `dec ecx; jnz +0` calling/jumping to
        // page 1 (CODE + 0x1000), which adds 1 to eax and jumps back to loop.
        // At CODE + 0x0000:
        //   jmp CODE + 0x1000       (E9 FB 0F 00 00) -> next = CODE + 5
        // At CODE + 0x0005:
        //   dec ecx                 (49)
        //   jnz CODE + 0x0000       (75 F8) -> 0x0008 - 8 = 0x0000
        //   jmp CODE + 0x3000       (E9 F3 2F 00 00) -> trap!
        let mut p0 = vec![0x90u8; 0x1000];
        p0[0] = 0xE9;
        p0[1..5].copy_from_slice(&(0x1000i32 - 5).to_le_bytes());
        p0[5] = 0x49; // dec ecx
        p0[6] = 0x75; // jnz rel8
        p0[7] = (-8i8) as u8;
        p0[8] = 0xE9;
        p0[9..13].copy_from_slice(&(0x3000i32 - 13).to_le_bytes());
        ram.write(CODE, &p0);

        // Page 1 (PA = CODE + 0x1000): `add eax, 1; jmp CODE + 0x0005`
        let mut p1 = vec![0x90u8; 0x1000];
        p1[0..3].copy_from_slice(&[0x83, 0xC0, 0x01]); // add eax, 1
        p1[3] = 0xE9;
        p1[4..8].copy_from_slice(&(5i32 - 0x1008).to_le_bytes());
        ram.write(CODE + 0x1000, &p1);

        // Page 2 (PA = CODE + 0x2000): `add eax, 10; jmp CODE + 0x0005`
        let mut p2 = vec![0x90u8; 0x1000];
        p2[0..3].copy_from_slice(&[0x83, 0xC0, 0x0A]); // add eax, 10
        p2[3] = 0xE9;
        p2[4..8].copy_from_slice(&(5i32 - 0x1008).to_le_bytes());
        ram.write(CODE + 0x2000, &p2);

        let mut ctx = Context::default();
        ctx.regs.eip = CODE;
        ctx.regs.gpr[0] = 0; // EAX
        ctx.regs.gpr[1] = 10; // ECX
        let exit = cpu.run(&mut ctx, &mut xb_cpu_x64::testing::NoBus, RunFlags::default());
        assert_eq!(exit, Exit::Trap);
        assert_eq!(ctx.regs.gpr[0], 10);

        // 1. Page-table remap: map VA CODE + 0x1000 -> PA CODE + 0x2000 (+10).
        cpu.map(CODE + 0x1000, CODE + 0x2000, 0x1000, Access::ReadWrite);
        ctx.regs.eip = CODE;
        ctx.regs.gpr[0] = 0;
        ctx.regs.gpr[1] = 10;
        let exit = cpu.run(&mut ctx, &mut xb_cpu_x64::testing::NoBus, RunFlags::default());
        assert_eq!(exit, Exit::Trap);
        assert_eq!(ctx.regs.gpr[0], 100, "direct chain must unlink after Mapper::map");

        // 2. Host code invalidation (SMC / invalidate_code): patch `add eax, 10` -> `add eax, 3`.
        ram.write(CODE + 0x2000 + 2, &[3]);
        cpu.invalidate_code(CODE + 0x2000, 4);
        ctx.regs.eip = CODE;
        ctx.regs.gpr[0] = 0;
        ctx.regs.gpr[1] = 10;
        let exit = cpu.run(&mut ctx, &mut xb_cpu_x64::testing::NoBus, RunFlags::default());
        assert_eq!(exit, Exit::Trap);
        assert_eq!(ctx.regs.gpr[0], 30, "direct chain must unlink after invalidate_code");

        // 3. Trap-range update covering CODE + 0x1000 must break the direct link.
        cpu.set_trap_range(CODE + 0x1000, 0x1000);
        ctx.regs.eip = CODE;
        ctx.regs.gpr[0] = 0;
        ctx.regs.gpr[1] = 10;
        let exit = cpu.run(&mut ctx, &mut xb_cpu_x64::testing::NoBus, RunFlags::default());
        assert_eq!(exit, Exit::Trap);
        assert_eq!(ctx.regs.eip, CODE + 0x1000, "direct chain must unlink after set_trap_range");
    }
}

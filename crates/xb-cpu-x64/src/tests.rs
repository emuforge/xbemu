//! Tests of the translator: the snippets of [`crate::testing`], the
//! backend-neutral conformance cases of `xb-cpu-kvm` (run here, and compared
//! with the KVM backend when the host has it), and what only this backend
//! has (device operand sizes, the translation cache, native comparison).

use std::os::fd::{AsFd, FromRawFd, OwnedFd};
use std::sync::Arc;

use iced_x86::code_asm::*;
use xb_cpu::{Access, Bus, Context, Cpu, Exit, FaultAction, Mapper, RunFlags, eflags, reg};
use xb_types::mem::PhysMem;

use crate::X64Cpu;
use crate::testing::{self as t, NoBus, Snippet};

/// Guest RAM: a memfd and the test's own view of it.
struct Ram {
    fd: OwnedFd,
    ptr: *mut u8,
    len: usize,
}

// SAFETY: a shared mapping; tests coordinate their accesses.
unsafe impl Send for Ram {}
// SAFETY: as above.
unsafe impl Sync for Ram {}

impl Ram {
    fn new(len: u32) -> Arc<Self> {
        // SAFETY: creating and mapping a fresh memory object.
        unsafe {
            let fd = libc::memfd_create(c"xb-cpu-x64-test".as_ptr(), libc::MFD_CLOEXEC);
            assert!(fd >= 0);
            assert_eq!(libc::ftruncate(fd, libc::off_t::from(len)), 0);
            let ptr = libc::mmap(
                std::ptr::null_mut(),
                len as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );
            assert_ne!(ptr, libc::MAP_FAILED);
            Arc::new(Self { fd: OwnedFd::from_raw_fd(fd), ptr: ptr.cast(), len: len as usize })
        }
    }

    #[expect(clippy::mut_from_ref, reason = "test-only view of shared memory")]
    fn bytes(&self) -> &mut [u8] {
        // SAFETY: the mapping is `len` bytes; the tests are the only users.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl PhysMem for Ram {
    fn size(&self) -> u32 {
        self.len as u32
    }
    fn read(&self, pa: u32, buf: &mut [u8]) -> bool {
        let Some(s) = self.bytes().get(pa as usize..pa as usize + buf.len()) else { return false };
        buf.copy_from_slice(s);
        true
    }
    fn write(&self, pa: u32, data: &[u8]) -> bool {
        let Some(s) = self.bytes().get_mut(pa as usize..pa as usize + data.len()) else {
            return false;
        };
        s.copy_from_slice(data);
        true
    }
}

fn machine() -> (X64Cpu, Arc<Ram>) {
    let ram = Ram::new(t::RAM_SIZE);
    let mut cpu = X64Cpu::new(ram.fd.as_fd(), t::RAM_SIZE).expect("backend");
    t::map_machine(&mut cpu);
    (cpu, ram)
}

fn asm32(build: impl FnOnce(&mut CodeAssembler) -> Result<(), IcedError>) -> Snippet {
    Snippet::new("test", build)
}

/// A bus that records device and port traffic and answers from a table.
#[derive(Default)]
struct RecBus {
    log: Vec<(char, u32, u8, u32)>,
    read_value: u32,
    tsc: u64,
}

impl Bus for RecBus {
    fn mmio_read(&mut self, pa: u32, size: u8) -> u32 {
        self.log.push(('r', pa, size, 0));
        self.read_value
    }
    fn mmio_write(&mut self, pa: u32, size: u8, value: u32) {
        self.log.push(('w', pa, size, value));
    }
    fn io_read(&mut self, port: u16, size: u8) -> u32 {
        self.log.push(('i', u32::from(port), size, 0));
        self.read_value
    }
    fn io_write(&mut self, port: u16, size: u8, value: u32) {
        self.log.push(('o', u32::from(port), size, value));
    }
    fn page_fault(&mut self, _va: u32, _pa: Option<u32>, _write: bool) -> FaultAction {
        FaultAction::Raise
    }
    fn tsc(&mut self) -> u64 {
        self.tsc
    }
}

#[test]
fn every_snippet_ends_in_its_expected_state() {
    let (mut cpu, ram) = machine();
    for s in t::snippets() {
        s.run(&mut cpu, ram.bytes(), &mut NoBus).unwrap_or_else(|e| panic!("{e}"));
        // And again from the cache's point of view: same code, fresh load.
        s.run(&mut cpu, ram.bytes(), &mut NoBus).unwrap_or_else(|e| panic!("second run: {e}"));
    }
}

#[test]
fn snippets_run_when_the_kernel_sets_the_segment_base() {
    let ram = Ram::new(t::RAM_SIZE);
    let mut cpu = X64Cpu::with_segment_base(ram.fd.as_fd(), t::RAM_SIZE, false).expect("backend");
    t::map_machine(&mut cpu);
    for s in t::snippets() {
        s.run(&mut cpu, ram.bytes(), &mut NoBus).unwrap_or_else(|e| panic!("{e}"));
    }
}

#[test]
fn the_conformance_cases_pass_and_agree_with_kvm() {
    use xb_cpu_kvm::testing as k;
    let kvm = xb_cpu_kvm::KvmCpu::probe();
    if let Err(e) = &kvm {
        println!("KVM is not available ({e}): the cases run on the translator only");
    }
    let mut disagreements = Vec::new();
    for case in k::cases() {
        let ram = Ram::new(k::RAM_SIZE);
        let mut cpu = X64Cpu::new(ram.fd.as_fd(), k::RAM_SIZE).expect("backend");
        let mine = k::run_case(case, &mut cpu, ram.clone())
            .unwrap_or_else(|e| panic!("case {} on x64: {e}", case.name));
        if kvm.is_ok() {
            let ram = Ram::new(k::RAM_SIZE);
            let mut cpu =
                xb_cpu_kvm::KvmCpu::new(ram.fd.as_fd(), k::RAM_SIZE).expect("kvm backend");
            let theirs = k::run_case(case, &mut cpu, ram.clone())
                .unwrap_or_else(|e| panic!("case {} on kvm: {e}", case.name));
            if case.exact && mine != theirs {
                disagreements.push(format!("{}:\n  x64 {mine:x?}\n  kvm {theirs:x?}", case.name));
            }
        }
    }
    assert!(disagreements.is_empty(), "backends disagree:\n{}", disagreements.join("\n"));
}

#[test]
fn device_registers_are_read_and_written_in_every_operand_size() {
    const MMIO: u32 = 0xFD00_0000;
    let (mut cpu, ram) = machine();
    cpu.map_mmio(MMIO, MMIO, 0x1000);
    let s = asm32(|c| {
        c.mov(esi, MMIO)?;
        c.mov(al, byte_ptr(esi + 1))?;
        c.mov(cx, word_ptr(esi + 2))?;
        c.mov(edx, dword_ptr(esi + 4))?;
        c.movzx(edi, byte_ptr(esi + 8))?;
        c.mov(byte_ptr(esi + 0x10), 0x12)?;
        c.mov(word_ptr(esi + 0x12), cx)?;
        c.mov(dword_ptr(esi + 0x14), 0xDEAD_BEEFu32)?;
        c.or(dword_ptr(esi + 0x18), 0x0F00_0000)?; // read, modify, write
        c.test(dword_ptr(esi + 0x1C), 0x80)?; // read only
        c.setnz(bl)?;
        c.movq(mm0, qword_ptr(esi + 0x20))?; // two doublewords
        c.movq(qword_ptr(esi + 0x28), mm0)?;
        c.emms()?;
        c.push(dword_ptr(esi + 0x30))?;
        c.pop(ebp)
    });
    let mut bus = RecBus { read_value: 0x8899_AABB, ..RecBus::default() };
    let ctx = s.run(&mut cpu, ram.bytes(), &mut bus).unwrap();
    assert_eq!(ctx.regs.gpr[reg::EAX] & 0xFF, 0xBB);
    assert_eq!(ctx.regs.gpr[reg::ECX], 0xAABB);
    assert_eq!(ctx.regs.gpr[reg::EDX], 0x8899_AABB);
    assert_eq!(ctx.regs.gpr[reg::EDI], 0xBB);
    assert_eq!(ctx.regs.gpr[reg::EBX] & 0xFF, 1);
    assert_eq!(ctx.regs.gpr[reg::EBP], 0x8899_AABB);
    let v = 0x8899_AABB;
    assert_eq!(
        bus.log,
        vec![
            ('r', MMIO + 1, 1, 0),
            ('r', MMIO + 2, 2, 0),
            ('r', MMIO + 4, 4, 0),
            ('r', MMIO + 8, 1, 0),
            ('w', MMIO + 0x10, 1, 0x12),
            ('w', MMIO + 0x12, 2, 0xAABB),
            ('w', MMIO + 0x14, 4, 0xDEAD_BEEF),
            ('r', MMIO + 0x18, 4, 0),
            ('w', MMIO + 0x18, 4, v | 0x0F00_0000),
            ('r', MMIO + 0x1C, 4, 0),
            ('r', MMIO + 0x20, 4, 0),
            ('r', MMIO + 0x24, 4, 0),
            ('w', MMIO + 0x28, 4, v),
            ('w', MMIO + 0x2C, 4, v),
            ('r', MMIO + 0x30, 4, 0),
        ]
    );
    assert_eq!(cpu.stats().mmio, 12);
}

#[test]
fn a_device_access_that_repeats_is_made_at_its_site_without_a_fault() {
    const MMIO: u32 = 0xFD00_0000;
    const PASSES: u32 = 6;
    let (mut cpu, ram) = machine();
    cpu.map_mmio(MMIO, MMIO, 0x1000);
    let s = asm32(|c| {
        let mut top = c.create_label();
        c.mov(esi, MMIO)?;
        c.mov(ecx, PASSES)?;
        c.xor(ebx, ebx)?;
        c.set_label(&mut top)?;
        c.mov(eax, dword_ptr(esi + 4))?;
        c.mov(ah, byte_ptr(esi + 1))?;
        c.movzx(edi, byte_ptr(esi + 8))?;
        c.mov(byte_ptr(esi + 0x10), 0x12)?;
        c.mov(word_ptr(esi + 0x12), cx)?;
        c.mov(dword_ptr(esi + 0x14), 0xDEAD_BEEFu32)?;
        c.test(dword_ptr(esi + 0x1C), 0x80)?;
        c.setnz(dl)?;
        c.add(bl, dl)?;
        c.cmp(byte_ptr(esi + 0x20), 0xBB)?;
        c.sete(dl)?;
        c.add(bh, dl)?;
        c.mov(ebp, dword_ptr(0xFD00_0024u32))?; // moffs
        c.dec(ecx)?;
        c.jnz(top)
    });
    let mut bus = RecBus { read_value: 0x8899_AABB, ..RecBus::default() };
    let ctx = s.run(&mut cpu, ram.bytes(), &mut bus).unwrap();
    let v = 0x8899_AABB;
    assert_eq!(ctx.regs.gpr[reg::EAX], (v & !0xFF00) | 0xBB00);
    assert_eq!(ctx.regs.gpr[reg::EDI], 0xBB);
    assert_eq!(ctx.regs.gpr[reg::EBX], PASSES << 8 | PASSES, "every TEST and CMP set the flags");
    assert_eq!(ctx.regs.gpr[reg::EBP], v);
    let pass = |n: u32| {
        vec![
            ('r', MMIO + 4, 4, 0),
            ('r', MMIO + 1, 1, 0),
            ('r', MMIO + 8, 1, 0),
            ('w', MMIO + 0x10, 1, 0x12),
            ('w', MMIO + 0x12, 2, n),
            ('w', MMIO + 0x14, 4, 0xDEAD_BEEF),
            ('r', MMIO + 0x1C, 4, 0),
            ('r', MMIO + 0x20, 1, 0),
            ('r', MMIO + 0x24, 4, 0),
        ]
    };
    let all: Vec<_> = (1..=PASSES).rev().flat_map(pass).collect();
    assert_eq!(bus.log, all, "the same accesses in every pass");
    let st = cpu.stats();
    assert_eq!(st.mmio, u64::from(9 * PASSES));
    assert_eq!(st.mmio_sites, u64::from(9 * (PASSES - 1)), "after the first pass, at the sites");
}

#[test]
fn each_context_keeps_its_own_x87_stack_across_runs() {
    // Two guest threads take turns, as the kernel switches them: each pushes
    // a value on its x87 stack, leaves for the kernel, and pops it later. The
    // processor keeps the running context's x87 registers between runs, so a
    // switch has to load the other's.
    let (mut cpu, ram) = machine();
    let push = t::CODE;
    let pop = t::CODE + 0x40;
    let jmp_end = |at: u32| {
        let mut b = vec![0xE9];
        b.extend(t::END.wrapping_sub(at + 5).to_le_bytes());
        b
    };
    let mut code = vec![0xDB, 0x03]; // fild dword [ebx]
    code.extend(jmp_end(push + 2));
    let at = push as usize;
    ram.bytes()[at..at + code.len()].copy_from_slice(&code);
    let mut code = vec![0xDB, 0x1E]; // fistp dword [esi]
    code.extend(jmp_end(pop + 2));
    let at = pop as usize;
    ram.bytes()[at..at + code.len()].copy_from_slice(&code);
    cpu.invalidate_code(t::CODE, t::CODE_LEN);
    let (a_in, b_in, a_out, b_out) = (t::DATA, t::DATA + 4, t::DATA + 8, t::DATA + 12);
    ram.bytes()[a_in as usize..a_in as usize + 4].copy_from_slice(&11u32.to_le_bytes());
    ram.bytes()[b_in as usize..b_in as usize + 4].copy_from_slice(&22u32.to_le_bytes());
    let context = |src: u32, dst: u32| {
        let mut ctx = Context::default();
        ctx.regs.eip = push;
        ctx.regs.eflags = 0x202;
        ctx.regs.fs_base = t::FS_BASE;
        ctx.regs.gpr[reg::EBX] = src;
        ctx.regs.gpr[reg::ESI] = dst;
        ctx
    };
    let (mut a, mut b) = (context(a_in, a_out), context(b_in, b_out));
    let mut run = |ctx: &mut Context| {
        let exit = cpu.run(ctx, &mut NoBus, RunFlags::default());
        assert_eq!((exit, ctx.regs.eip), (Exit::Trap, t::END));
    };
    run(&mut a);
    run(&mut b);
    a.regs.eip = pop;
    run(&mut a);
    b.regs.eip = pop;
    run(&mut b);
    let word =
        |va: u32| u32::from_le_bytes(ram.bytes()[va as usize..va as usize + 4].try_into().unwrap());
    assert_eq!((word(a_out), word(b_out)), (11, 22), "each popped its own value");
}

#[test]
fn port_io_rdtsc_and_cpuid_go_through_the_bus() {
    let (mut cpu, ram) = machine();
    let s = asm32(|c| {
        c.mov(edx, 0xCF8)?;
        c.mov(eax, 0x8000_0010u32)?;
        c.out(dx, eax)?;
        c.in_(al, 0x61)?;
        c.mov(edi, eax)?;
        c.rdtsc()?;
        c.mov(esi, eax)?;
        c.mov(ebp, edx)?;
        c.mov(eax, 1)?;
        c.cpuid()
    });
    let mut bus = RecBus { read_value: 0x77, tsc: 0x1234_5678_9ABC, ..RecBus::default() };
    let ctx = s.run(&mut cpu, ram.bytes(), &mut bus).unwrap();
    assert_eq!(bus.log, vec![('o', 0xCF8, 4, 0x8000_0010), ('i', 0x61, 1, 0)]);
    assert_eq!(ctx.regs.gpr[reg::EDI], 0x8000_0077);
    assert_eq!((ctx.regs.gpr[reg::EBP], ctx.regs.gpr[reg::ESI]), (0x1234, 0x5678_9ABC));
    let id = xb_cpu::cpuid(1);
    assert_eq!(
        [
            ctx.regs.gpr[reg::EAX],
            ctx.regs.gpr[reg::EBX],
            ctx.regs.gpr[reg::ECX],
            ctx.regs.gpr[reg::EDX]
        ],
        id
    );
}

#[test]
fn rdtsc_preserves_registers_flags_and_xmm_in_block() {
    let (mut cpu, ram) = machine();
    let s = asm32(|c| {
        c.movups(xmm0, xmmword_ptr(ebx))?;
        c.movups(xmm1, xmmword_ptr(ebx + 16))?;
        c.movups(xmm7, xmmword_ptr(ebx + 32))?;
        c.mov(ebx, 0x1111_2222u32)?;
        c.mov(ecx, 0x3333_4444u32)?;
        c.mov(esi, 0x5555_6666u32)?;
        c.mov(edi, 0x7777_8888u32)?;
        c.mov(ebp, 0x9999_AAAAu32)?;
        // Set CF=1 and DF=1, then run RDTSC twice inside the same block.
        c.stc()?;
        c.std()?;
        c.rdtsc()?;
        c.rdtsc()?;
        // Capture flags into EBP and clear DF before returning.
        c.pushfd()?;
        c.cld()?;
        c.pop(ebp)?;
        c.rdtsc()
    })
    .mem(t::DATA, &[0x11; 16])
    .mem(t::DATA + 16, &[0x22; 16])
    .mem(t::DATA + 32, &[0x77; 16]);
    let mut bus = RecBus { tsc: 0xDEAD_BEEF_CAFE_BABE, ..RecBus::default() };
    let ctx = s.run(&mut cpu, ram.bytes(), &mut bus).unwrap();
    assert_eq!(ctx.regs.gpr[reg::EAX], 0xCAFE_BABE);
    assert_eq!(ctx.regs.gpr[reg::EDX], 0xDEAD_BEEF);
    assert_eq!(ctx.regs.gpr[reg::EBX], 0x1111_2222);
    assert_eq!(ctx.regs.gpr[reg::ECX], 0x3333_4444);
    assert_eq!(ctx.regs.gpr[reg::ESI], 0x5555_6666);
    assert_eq!(ctx.regs.gpr[reg::EDI], 0x7777_8888);
    // CF (bit 0) and DF (bit 10) must survive RDTSC untouched.
    assert_ne!(ctx.regs.gpr[reg::EBP] & 0x001, 0, "CF must survive RDTSC");
    assert_ne!(ctx.regs.gpr[reg::EBP] & 0x400, 0, "DF must survive RDTSC");
    // XMM0, XMM1, XMM7 must survive RDTSC untouched (verified in FXSAVE area).
    assert_eq!(&ctx.fx.0[160..176], &[0x11; 16]);
    assert_eq!(&ctx.fx.0[176..192], &[0x22; 16]);
    assert_eq!(&ctx.fx.0[272..288], &[0x77; 16]);
    // All three RDTSC instructions executed inside a single translated block.
    assert_eq!(cpu.stats().enters, 1, "RDTSC must not exit translated code");
}

#[test]
fn cli_sti_and_popfd_track_if_and_exit_when_interruptible() {
    let (mut cpu, ram) = machine();
    let s = asm32(|c| {
        c.cli()?;
        c.pushfd()?;
        c.pop(eax)?;
        c.inc(ecx)?;
        c.sti()?;
        c.inc(ecx)?;
        c.cli()?;
        c.push(0x202)?;
        c.popfd()?;
        c.inc(ecx)
    });
    s.load(&mut cpu, ram.bytes());
    let mut ctx = s.context();
    let wait = RunFlags { exit_when_interruptible: true, ..RunFlags::default() };
    // Already interruptible: at once, nothing run.
    assert_eq!(cpu.run(&mut ctx, &mut NoBus, wait), Exit::Kicked);
    assert_eq!(ctx.regs.eip, t::CODE);
    ctx.regs.eflags &= !eflags::IF;
    assert_eq!(cpu.run(&mut ctx, &mut NoBus, wait), Exit::Kicked);
    assert_eq!(ctx.regs.gpr[reg::EAX], 0x002, "pushfd shows IF clear");
    assert_eq!(ctx.regs.gpr[reg::ECX], 1, "stopped right after sti");
    assert_ne!(ctx.regs.eflags & eflags::IF, 0);
    // Without the flag the sti passes; the kernel asks again once IF is off.
    ctx.regs.eflags &= !eflags::IF;
    ctx.regs.eip = t::CODE;
    ctx.regs.gpr[reg::ECX] = 0;
    assert_eq!(cpu.run(&mut ctx, &mut NoBus, RunFlags::default()), Exit::Trap);
    assert_eq!(ctx.regs.gpr[reg::ECX], 3);
    assert_ne!(ctx.regs.eflags & eflags::IF, 0);
    // popfd enabling interrupts stops too.
    ctx.regs.eip = t::CODE + 6; // the second cli
    ctx.regs.eflags &= !eflags::IF;
    let at = (0..40).map(|o| t::CODE + o).find(|&a| ram.bytes()[a as usize] == 0x9D).unwrap();
    assert_eq!(cpu.run(&mut ctx, &mut NoBus, wait), Exit::Kicked);
    assert_eq!(ctx.regs.eip, at + 1, "stopped right after popfd");
}

#[test]
fn x87_and_sse_state_belongs_to_the_context() {
    let (mut cpu, ram) = machine();
    // Leaves values in ST0, MM-free x87 and XMM3, then traps.
    let load = asm32(|c| {
        c.fld(qword_ptr(ebx))?;
        c.movups(xmm3, xmmword_ptr(ebx + 8))
    })
    .mem(t::DATA, &2.5f64.to_le_bytes())
    .mem(t::DATA + 8, &[0xA5; 16]);
    let mut a = load.run(&mut cpu, ram.bytes(), &mut NoBus).unwrap();
    assert_eq!(&a.fx.0[160 + 48..160 + 64], &[0xA5; 16], "XMM3 in the FXSAVE image");
    assert_eq!(a.fx.0[4], 0x80, "one x87 register in use");
    // Another context runs code that fills its own state.
    let other = asm32(|c| {
        c.fldz()?;
        c.fldpi()?;
        c.xorps(xmm3, xmm3)
    });
    let b = other.run(&mut cpu, ram.bytes(), &mut NoBus).unwrap();
    assert_eq!(&b.fx.0[160 + 48..160 + 64], &[0; 16]);
    // Back in the first: its ST0 and XMM3 are as it left them.
    let store = asm32(|c| {
        c.fstp(qword_ptr(ebx + 0x40))?;
        c.movups(xmmword_ptr(ebx + 0x48), xmm3)
    });
    store.load(&mut cpu, ram.bytes());
    a.regs.eip = t::CODE;
    assert_eq!(cpu.run(&mut a, &mut NoBus, RunFlags::default()), Exit::Trap);
    let d = t::DATA as usize;
    assert_eq!(&ram.bytes()[d + 0x40..d + 0x48], &2.5f64.to_le_bytes());
    assert_eq!(&ram.bytes()[d + 0x48..d + 0x58], &[0xA5; 16]);
    assert_eq!(a.fx.0[4], 0, "the x87 stack is empty again");
}

#[test]
fn modifying_an_instruction_that_already_ran_runs_the_new_one() {
    let (mut cpu, ram) = machine();
    // l: mov eax, 1 (the immediate becomes 2 after the first pass through
    // the contiguous window, another view of the same page); two passes.
    let s = asm32(|c| {
        let mut l = c.create_label();
        c.mov(ecx, 2)?;
        c.set_label(&mut l)?;
        c.mov(eax, 1)?;
        c.add(edx, eax)?;
        c.mov(byte_ptr(t::WINDOW + t::CODE + 6), 2)?;
        c.dec(ecx)?;
        c.jnz(l)
    });
    let ctx = s.run(&mut cpu, ram.bytes(), &mut NoBus).unwrap();
    assert_eq!(ctx.regs.gpr[reg::EDX], 3);
    assert!(cpu.stats().code_writes >= 1);
}

#[test]
fn a_page_of_data_beside_code_stops_being_watched() {
    let (mut cpu, ram) = machine();
    // A counter stored next to the loop that increments it.
    let s = asm32(|c| {
        let mut l = c.create_label();
        c.mov(ecx, 1000)?;
        c.set_label(&mut l)?;
        c.inc(dword_ptr(t::CODE + 0x800))?;
        c.dec(ecx)?;
        c.jnz(l)
    });
    ram.bytes()[t::CODE as usize + 0x800..][..4].fill(0);
    s.run(&mut cpu, ram.bytes(), &mut NoBus).unwrap();
    assert_eq!(ram.read_u32(t::CODE + 0x800), 1000);
    let writes = cpu.stats().code_writes;
    assert!((1..200).contains(&writes), "{writes} faulting writes: the page was given up on");
}

#[test]
fn the_cache_flushes_under_live_calls_and_goes_on() {
    let (mut cpu, ram) = machine();
    cpu.set_code_limit(0);
    // 6000 tiny functions called through a table of addresses, from inside
    // a call: more code than the reduced cache holds.
    let mut code = Vec::new();
    let funcs = t::CODE + 0x1000;
    let s = asm32(|c| {
        let mut body = c.create_label();
        let mut l = c.create_label();
        let mut end = c.create_label();
        c.call(body)?;
        c.jmp(end)?;
        c.set_label(&mut body)?;
        c.mov(esi, funcs)?;
        c.mov(ecx, 6000)?;
        c.set_label(&mut l)?;
        c.call(esi)?;
        c.add(esi, 16)?;
        c.dec(ecx)?;
        c.jnz(l)?;
        c.ret()?;
        c.set_label(&mut end)?;
        c.nop()
    });
    for _ in 0..6000 {
        code.extend_from_slice(&[0x40, 0x83, 0xC2, 0x02, 0x90, 0x90, 0xEB, 0x00, 0xC3]); // inc eax; add edx, 2; jmp +0; ret
        code.extend_from_slice(&[0x90; 7]);
    }
    ram.bytes()[funcs as usize..funcs as usize + code.len()].copy_from_slice(&code);
    let ctx = s.run(&mut cpu, ram.bytes(), &mut NoBus).unwrap();
    assert_eq!((ctx.regs.gpr[reg::EAX], ctx.regs.gpr[reg::EDX]), (6000, 12000));
    assert!(cpu.stats().flushes >= 1, "{:?}", cpu.stats());
}

#[test]
fn calls_never_returned_from_do_not_overflow_the_shadow_stack() {
    let (mut cpu, ram) = machine();
    // call $+5; pop eax, half a million times in one stretch of guest code.
    let s = asm32(|c| {
        let mut l = c.create_label();
        c.mov(ecx, 500_000)?;
        c.set_label(&mut l)?;
        c.db(&[0xE8, 0, 0, 0, 0])?;
        c.pop(eax)?;
        c.dec(ecx)?;
        c.jnz(l)
    });
    let ctx = s.run(&mut cpu, ram.bytes(), &mut NoBus).unwrap();
    assert_eq!(ctx.regs.gpr[reg::ESP], t::STACK_TOP);
    assert_eq!(ctx.regs.gpr[reg::EAX], t::CODE + 10);
}

#[test]
fn an_instruction_without_a_translation_is_fatal_with_its_bytes() {
    let (mut cpu, ram) = machine();
    // inc eax; then a far jump, which nothing here runs.
    let s = Snippet::bytes("far jump", vec![0x40, 0xEA, 0x00, 0x10, 0x00, 0x00, 0x08, 0x00]);
    s.load(&mut cpu, ram.bytes());
    let mut ctx = s.context();
    let Exit::Fatal(msg) = cpu.run(&mut ctx, &mut NoBus, RunFlags::default()) else {
        panic!("not fatal")
    };
    assert!(msg.contains("ea 00 10 00 00 08 00"), "{msg}");
    assert_eq!(ctx.regs.eip, t::CODE + 1);
    assert_eq!(ctx.regs.gpr[reg::EAX], 1);
}

#[test]
fn a_page_fault_reports_the_instruction_and_registers_then_retries() {
    const HOLE: u32 = 0x4000_0000;
    struct Faults(Vec<(u32, Option<u32>, bool)>);
    impl Bus for Faults {
        fn mmio_read(&mut self, _: u32, _: u8) -> u32 {
            0
        }
        fn mmio_write(&mut self, _: u32, _: u8, _: u32) {}
        fn io_read(&mut self, _: u16, _: u8) -> u32 {
            0
        }
        fn io_write(&mut self, _: u16, _: u8, _: u32) {}
        fn page_fault(&mut self, va: u32, pa: Option<u32>, write: bool) -> FaultAction {
            self.0.push((va, pa, write));
            FaultAction::Raise
        }
        fn tsc(&mut self) -> u64 {
            0
        }
    }
    let (mut cpu, ram) = machine();
    let s = asm32(|c| {
        c.mov(eax, 5)?;
        c.stc()?;
        c.push(eax)?;
        c.add(dword_ptr(esi + 0x10), eax)?; // faults; nothing changed
        c.pop(ecx)?;
        c.adc(eax, 0)
    })
    .reg(reg::ESI, HOLE);
    s.load(&mut cpu, ram.bytes());
    let mut ctx = s.context();
    let mut bus = Faults(Vec::new());
    let exit = cpu.run(&mut ctx, &mut bus, RunFlags::default());
    assert_eq!(exit, Exit::Exception { vector: 14, error_code: 2, address: HOLE + 0x10 });
    // A read-modify-write instruction faults as a write, as on the processor.
    assert_eq!(bus.0, vec![(HOLE + 0x10, None, true)]);
    assert_eq!(ctx.regs.eip, t::CODE + 7, "the add");
    assert_eq!(ctx.regs.gpr[reg::ESP], t::STACK_TOP - 4);
    assert_eq!(ctx.regs.gpr[reg::EAX], 5);
    assert_ne!(ctx.regs.eflags & eflags::CF, 0);
    // The kernel maps the page; the same context goes on.
    cpu.map(HOLE, 0x40_0000, 0x1000, Access::ReadWrite);
    ram.write_u32(0x40_0010, 100);
    assert_eq!(cpu.run(&mut ctx, &mut bus, RunFlags::default()), Exit::Trap);
    assert_eq!(ram.read_u32(0x40_0010), 105);
    assert_eq!(ctx.regs.gpr[reg::EAX], 5, "adc saw the add's carry, not the stc's");
    assert_eq!(ctx.regs.gpr[reg::ECX], 5);
}

/// Runs `code` (register-only instructions that mean the same in 64-bit
/// mode) on the host: EAX, ECX, EDX, EBX and the arithmetic flags in and out.
fn native(code: &[u8], regs: [u32; 4], flags: u32) -> ([u32; 4], u32) {
    let mut a = CodeAssembler::new(64).unwrap();
    // fn(state: *mut [u32; 5]) with state = eax, ecx, edx, ebx, flags
    a.push(rbx).unwrap();
    a.mov(r8, rdi).unwrap();
    a.mov(eax, dword_ptr(r8)).unwrap();
    a.mov(ecx, dword_ptr(r8 + 4)).unwrap();
    a.mov(edx, dword_ptr(r8 + 8)).unwrap();
    a.mov(ebx, dword_ptr(r8 + 12)).unwrap();
    a.mov(r9d, dword_ptr(r8 + 16)).unwrap();
    a.push(r9).unwrap();
    a.popfq().unwrap();
    a.db(code).unwrap();
    a.pushfq().unwrap();
    a.pop(r9).unwrap();
    a.mov(dword_ptr(r8), eax).unwrap();
    a.mov(dword_ptr(r8 + 4), ecx).unwrap();
    a.mov(dword_ptr(r8 + 8), edx).unwrap();
    a.mov(dword_ptr(r8 + 12), ebx).unwrap();
    a.mov(dword_ptr(r8 + 16), r9d).unwrap();
    a.pop(rbx).unwrap();
    a.ret().unwrap();
    let region = crate::host::ExecRegion::new(4096).unwrap();
    let bytes = a.assemble(region.ptr() as u64).unwrap();
    let mut state = [regs[0], regs[1], regs[2], regs[3], flags | 0x202];
    // SAFETY: the region holds the function just assembled for its address,
    // which follows the System V convention and touches only `state`.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), region.ptr(), bytes.len());
        let f: extern "sysv64" fn(*mut [u32; 5]) = std::mem::transmute(region.ptr());
        f(&mut state);
    }
    ([state[0], state[1], state[2], state[3]], state[4])
}

#[test]
fn register_arithmetic_matches_the_host_processor_flags_included() {
    const ARITH: u32 = 0x8D5;
    let forms: &[(&str, &[u8], u32)] = &[
        ("add", &[0x01, 0xC8], ARITH),
        ("adc", &[0x11, 0xD0], ARITH),
        ("sub", &[0x29, 0xCA], ARITH),
        ("sbb", &[0x19, 0xC1], ARITH),
        ("cmp", &[0x39, 0xD8], ARITH),
        ("neg", &[0xF7, 0xD8], ARITH),
        ("and/or/xor", &[0x21, 0xC8, 0x09, 0xD3, 0x31, 0xDA], ARITH),
        ("imul", &[0x0F, 0xAF, 0xC2], 0x801),
        ("imul imm", &[0x6B, 0xC9, 0x7B], 0x801),
        ("mul", &[0xF7, 0xE1], 0x801),
        ("shl cl", &[0xD3, 0xE0], 0x0C5),
        ("shr 1", &[0xD1, 0xE8], ARITH & !0x10),
        ("sar 3", &[0xC1, 0xF8, 0x03], 0x0C5),
        ("rol 7 / rcr 1", &[0xC1, 0xC0, 0x07, 0xD1, 0xDA], 0x001),
        ("shld / shrd", &[0x0F, 0xA4, 0xD0, 0x05, 0x0F, 0xAC, 0xC2, 0x07], 0x0C5),
        ("8-bit with high bytes", &[0x00, 0xE0, 0x10, 0xF5, 0x28, 0xDE, 0xFE, 0xC4], ARITH),
        ("16-bit", &[0x66, 0x01, 0xC8, 0x66, 0x29, 0xD3, 0x66, 0xF7, 0xDA], ARITH),
        ("bt family", &[0x0F, 0xA3, 0xC8, 0x0F, 0xAB, 0xCA, 0x0F, 0xBB, 0xC3], 0x001),
        ("lahf / sahf / cmc", &[0x9F, 0x80, 0xF4, 0xD5, 0x9E, 0xF5], ARITH & !0x800),
        ("setcc / cmov", &[0x39, 0xC8, 0x0F, 0x9C, 0xC2, 0x0F, 0x42, 0xD9], ARITH),
        ("xadd / bswap / cmpxchg", &[0x0F, 0xC1, 0xCA, 0x0F, 0xC8, 0x0F, 0xB1, 0xD9], ARITH),
    ];
    let (mut cpu, ram) = machine();
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        // Mix in edge values.
        match seed % 7 {
            0 => 0,
            1 => u32::MAX,
            2 => 0x8000_0000,
            _ => (seed >> 16) as u32,
        }
    };
    for &(name, code, mask) in forms {
        for _ in 0..24 {
            let regs = [rnd(), rnd(), rnd(), rnd()];
            let flags = rnd() & ARITH;
            let (want, want_flags) = native(code, regs, flags);
            let mut s = Snippet::bytes("native comparison", code.to_vec());
            s.regs[..4].copy_from_slice(&regs);
            s.eflags = flags | 0x202;
            let ctx = s.run(&mut cpu, ram.bytes(), &mut NoBus).unwrap();
            assert_eq!(&ctx.regs.gpr[..4], &want, "{name} of {regs:x?} with flags {flags:x}");
            assert_eq!(ctx.regs.eflags & mask, want_flags & mask, "{name}: flags of {regs:x?}");
        }
    }
}

#[test]
fn a_trap_round_trip_is_cheap() {
    let (mut cpu, ram) = machine();
    // l: call [ebx] (an import: an address in the trap range); jmp l
    let s = asm32(|c| {
        let mut l = c.create_label();
        c.set_label(&mut l)?;
        c.call(dword_ptr(ebx))?;
        c.jmp(l)
    })
    .mem32(t::DATA, &[t::TRAP + 0x40]);
    s.load(&mut cpu, ram.bytes());
    let mut ctx = s.context();
    let rounds = 200_000u32;
    let go = |cpu: &mut X64Cpu, ctx: &mut Context| {
        assert_eq!(cpu.run(ctx, &mut NoBus, RunFlags::default()), Exit::Trap);
        assert_eq!(ctx.regs.eip, t::TRAP + 0x40);
        // What the kernel does: pop the return address, resume there.
        ctx.regs.eip = ram.read_u32(ctx.regs.gpr[reg::ESP]);
        ctx.regs.gpr[reg::ESP] += 4;
    };
    for _ in 0..1000 {
        go(&mut cpu, &mut ctx);
    }
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        go(&mut cpu, &mut ctx);
    }
    let ns = start.elapsed().as_nanos() as f64 / f64::from(rounds);
    println!("trap round trip: {ns:.0} ns ({:?})", cpu.stats());
    assert!(ns < 20_000.0, "a trap round trip took {ns:.0} ns");
}

#[test]
fn set_tsc_runs_hardware_rdtsc_inline() {
    struct PanicTscBus;
    impl Bus for PanicTscBus {
        fn mmio_read(&mut self, _: u32, _: u8) -> u32 {
            0
        }
        fn mmio_write(&mut self, _: u32, _: u8, _: u32) {}
        fn io_read(&mut self, _: u16, _: u8) -> u32 {
            0
        }
        fn io_write(&mut self, _: u16, _: u8, _: u32) {}
        fn page_fault(&mut self, _: u32, _: Option<u32>, _: bool) -> FaultAction {
            FaultAction::Raise
        }
        fn tsc(&mut self) -> u64 {
            panic!("inline hardware RDTSC should not call Bus::tsc")
        }
    }
    let (mut cpu, ram) = machine();
    let origin = 0x1234_5678_9ABCu64;
    cpu.set_tsc(origin);
    let s = asm32(|c| {
        c.mov(ecx, 0xCAFE_BABEu32)?;
        c.stc()?;
        c.rdtsc()?;
        c.mov(esi, eax)?;
        c.mov(edi, edx)?;
        c.adc(ecx, 0)
    });
    s.load(&mut cpu, ram.bytes());
    let mut ctx = s.context();
    assert_eq!(cpu.run(&mut ctx, &mut PanicTscBus, RunFlags::default()), Exit::Trap);
    let got = u64::from(ctx.regs.gpr[reg::ESI]) | (u64::from(ctx.regs.gpr[reg::EDI]) << 32);
    let (after, hz) = cpu.guest_tsc(&mut PanicTscBus).expect("guest_tsc");
    assert_eq!(hz, xb_cpu::TSC_HZ);
    assert!(got >= origin, "got {got:#x} < origin {origin:#x}");
    assert!(after >= got, "after {after:#x} < got {got:#x}");
    assert_eq!(ctx.regs.gpr[reg::ECX], 0xCAFE_BABFu32, "carry flag preserved across RDTSC");
}

#[test]
fn zero_base_runs_memory_strings_calls_and_null_faults() {
    let ram = Ram::new(t::RAM_SIZE);
    let mut cpu = X64Cpu::new_zero_base(ram.fd.as_fd(), t::RAM_SIZE).expect("zero-base backend");
    assert_eq!(cpu.mem.base(), 0, "expected low 4 GiB zero-base mapping on x86-64 Linux");
    cpu.map(t::CODE, t::CODE, t::CODE_LEN, Access::ReadWrite);
    cpu.map(t::DATA, t::DATA, 0x1_0000, Access::ReadWrite);
    cpu.map(t::STACK, t::STACK, 0x1_0000, Access::ReadWrite);
    cpu.map(t::FS_BASE, t::FS_BASE, 0x1000, Access::ReadWrite);
    cpu.set_trap_range(t::TRAP, 0x1_0000);

    // Copy 4 dwords via REP MOVSD, call a helper, read FS:[4], return.
    let s = asm32(|c| {
        let mut helper = c.create_label();
        let mut done = c.create_label();
        c.mov(esi, t::DATA)?;
        c.mov(edi, t::DATA + 0x40)?;
        c.mov(ecx, 4)?;
        c.cld()?;
        c.rep().movsd()?;
        c.call(helper)?;
        c.jmp(done)?;
        c.set_label(&mut helper)?;
        c.mov(eax, dword_ptr(t::DATA + 0x4C))?;
        c.add(eax, dword_ptr(4).fs())?;
        c.ret()?;
        c.set_label(&mut done)?;
        c.nop()
    })
    .mem32(t::DATA, &[10, 20, 30, 40])
    .mem32(t::FS_BASE + 4, &[7]);
    s.load(&mut cpu, ram.bytes());
    let mut ctx = s.context();
    assert_eq!(cpu.run(&mut ctx, &mut NoBus, RunFlags::default()), Exit::Trap);
    assert_eq!(ctx.regs.gpr[reg::EAX], 47);
    assert_eq!(ram.read_u32(t::DATA + 0x40), 10);
    assert_eq!(ram.read_u32(t::DATA + 0x4C), 40);

    // Null-pointer access (< 0x10000) raises guest page fault vector 14.
    let s_null = asm32(|c| c.mov(eax, dword_ptr(0x10u32)));
    s_null.load(&mut cpu, ram.bytes());
    let mut ctx_null = s_null.context();
    assert_eq!(
        cpu.run(&mut ctx_null, &mut NoBus, RunFlags::default()),
        Exit::Exception { vector: 14, error_code: 0, address: 0x10 }
    );
}

#[test]
fn mmio_register_compares_and_tests_match_host_flags_at_sites() {
    const MMIO: u32 = 0xFD00_0000;
    const PASSES: u32 = 4;
    const ARITH: u32 = 0x8D5;
    // Nine MMIO register compare/test instructions covering 0x38..=0x3B and
    // 0x84..=0x85 across 8-, 16-, and 32-bit widths and high-byte registers.
    let (mut cpu, ram) = machine();
    cpu.map_mmio(MMIO, MMIO, 0x1000);
    let s = asm32(|c| {
        let mut top = c.create_label();
        c.mov(esi, MMIO)?;
        c.mov(edi, t::DATA)?;
        c.mov(eax, 0x0000_BB80)?; // al=0x80, ah=0xBB
        c.mov(ebx, 0x8899_AABBu32)?;
        c.mov(edx, 0x8000_0001u32)?;
        c.mov(ebp, 0x0000_0080)?;
        c.mov(ecx, PASSES)?;
        c.set_label(&mut top)?;
        // 0x39: cmp dword [esi+0x00], ebx (equal)
        c.cmp(dword_ptr(esi), ebx)?;
        c.pushfd()?;
        c.pop(dword_ptr(edi))?;
        c.add(edi, 4)?;
        // 0x3B: cmp edx, dword [esi+0x04] (signed overflow + borrow)
        c.cmp(edx, dword_ptr(esi + 4))?;
        c.pushfd()?;
        c.pop(dword_ptr(edi))?;
        c.add(edi, 4)?;
        // 0x38: cmp byte [esi+0x08], al (0xBB - 0x80 = 0x3B)
        c.cmp(byte_ptr(esi + 8), al)?;
        c.pushfd()?;
        c.pop(dword_ptr(edi))?;
        c.add(edi, 4)?;
        // 0x3A: cmp ah, byte [esi+0x09] (0xBB - 0xBB = 0)
        c.cmp(ah, byte_ptr(esi + 9))?;
        c.pushfd()?;
        c.pop(dword_ptr(edi))?;
        c.add(edi, 4)?;
        // 0x66 0x39: cmp word [esi+0x0A], dx (0xAABB - 0x0001)
        c.cmp(word_ptr(esi + 0x0A), dx)?;
        c.pushfd()?;
        c.pop(dword_ptr(edi))?;
        c.add(edi, 4)?;
        // 0x66 0x3B: cmp dx, word [esi+0x0C] (0x0001 - 0xAABB: borrow, OF)
        c.cmp(dx, word_ptr(esi + 0x0C))?;
        c.pushfd()?;
        c.pop(dword_ptr(edi))?;
        c.add(edi, 4)?;
        // 0x84: test byte [esi+0x10], al (0xBB & 0x80 = 0x80: SF, !ZF, !PF)
        c.test(byte_ptr(esi + 0x10), al)?;
        c.pushfd()?;
        c.pop(dword_ptr(edi))?;
        c.add(edi, 4)?;
        // 0x66 0x85: test word [esi+0x12], dx (0xAABB & 0x0001 = 1)
        c.test(word_ptr(esi + 0x12), dx)?;
        c.pushfd()?;
        c.pop(dword_ptr(edi))?;
        c.add(edi, 4)?;
        // 0x85: test dword [esi+0x14], ebp (0x8899_AABB & 0x80 = 0x80)
        c.test(dword_ptr(esi + 0x14), ebp)?;
        c.pushfd()?;
        c.pop(dword_ptr(edi))?;
        c.add(edi, 4)?;
        c.dec(ecx)?;
        c.jnz(top)
    });
    let mut bus = RecBus { read_value: 0x8899_AABB, ..RecBus::default() };
    s.run(&mut cpu, ram.bytes(), &mut bus).unwrap();
    // Pass 0 executed via host single-step (hardware flags); passes 1..PASSES
    // executed through sites::decode + sites::cmp_flags.
    for pass in 1..PASSES {
        for idx in 0..9u32 {
            let want = ram.read_u32(t::DATA + 4 * idx) & ARITH;
            let got = ram.read_u32(t::DATA + 4 * (pass * 9 + idx)) & ARITH;
            assert_eq!(
                got, want,
                "site pass {pass} op {idx}: flags {got:#x} != hardware {want:#x}"
            );
        }
    }
    let st = cpu.stats();
    assert_eq!(st.mmio, u64::from(9 * PASSES));
    assert_eq!(st.mmio_sites, u64::from(9 * (PASSES - 1)));
}

#[test]
fn self_check_retranslates_modified_code_on_an_unwatched_page() {
    let (mut cpu, ram) = machine();
    // Place two helpers on the same page as the data counter at CODE + 0x800:
    // - `helper` at CODE + 0x200 (ordinary short block)
    // - `edge_helper` at CODE + 0xFFA (6 bytes at the very end of the 4 KiB
    //   page, exercising page-contained `part` masking in `code_reads`)
    // Run 100 iterations to trip the unwatched threshold (64 data writes),
    // then patch both helpers directly on the unwatched page and verify
    // subsequent calls run the new code while preserving live guest flags.
    let helper = t::CODE + 0x200;
    let edge_helper = t::CODE + 0xFFA;
    let s = asm32(|c| {
        let mut warm = c.create_label();
        c.xor(edx, edx)?;
        c.mov(dword_ptr(t::CODE + 0x800), 0)?;
        c.mov(ecx, 100)?;
        c.set_label(&mut warm)?;
        c.inc(dword_ptr(t::CODE + 0x800))?;
        c.call(u64::from(helper))?;
        c.add(edx, eax)?;
        c.call(u64::from(edge_helper))?;
        c.add(edx, eax)?;
        c.dec(ecx)?;
        c.jnz(warm)?;
        // Patch `mov eax, 10` at `helper` to `mov eax, 99` and `mov eax, 5`
        // at `edge_helper` to `mov eax, 77` directly on the unwatched page.
        // Also flip unrelated bytes adjacent to both helpers to verify `other`
        // masks ignore non-code bytes.
        c.mov(dword_ptr(helper + 1), 99)?;
        c.mov(byte_ptr(helper + 6), 0x5A)?;
        c.mov(dword_ptr(edge_helper + 1), 77)?;
        c.mov(byte_ptr(edge_helper - 1), 0xA5)?;
        // Set CF=1 and call via direct chained calls; adc proves live flags
        // survive the inline self-check.
        c.stc()?;
        c.call(u64::from(helper))?;
        c.adc(edx, eax)?;
        c.stc()?;
        c.call(u64::from(edge_helper))?;
        c.adc(edx, eax)?;
        // Also call indirectly via register (L1 / dispatch entry).
        c.mov(esi, helper)?;
        c.clc()?;
        c.call(esi)?;
        c.adc(edx, eax)?;
        c.jmp(u64::from(t::END))
    })
    .at(0x200, |c| {
        c.mov(eax, 10)?;
        c.ret()
    })
    .at(0xFFA, |c| {
        c.mov(eax, 5)?;
        c.ret()
    });
    ram.bytes()[t::CODE as usize + 0x800..][..4].fill(0);
    let ctx = s.run(&mut cpu, ram.bytes(), &mut NoBus).unwrap();
    assert_eq!(ram.read_u32(t::CODE + 0x800), 100);
    // 100 * (10 + 5) + (99 + CF=1) + (77 + CF=1) + (99 + CF=0) = 1500 + 100 + 78 + 99 = 1777
    assert_eq!(ctx.regs.gpr[reg::EDX], 1777);
    let writes = cpu.stats().code_writes;
    assert!(
        (64..100).contains(&writes),
        "page should become unwatched after 64 data writes, got {writes}"
    );
}

#[test]
fn pentium3_rcp_and_rsqrt_match_tables_bit_for_bit() {
    use crate::p3_approx;

    let (mut cpu, ram) = machine();
    // Force table emulation so this test exercises the translated SSE2 lookup
    // sequence on both Intel and AMD hosts.
    cpu.set_p3_approx(true, true);

    let special: [u32; 16] = [
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x807F_FFFF,
        0x7F80_0000,
        0xFF80_0000,
        0x7FC0_0000,
        0xFFC0_0000,
        0x7F80_0001,
        0xFF80_0007,
        0xBF80_0000,
        0x3F80_0000,
        0x4000_0000,
        0x4040_0000,
        0x7E7F_FFFF,
        0x7E80_0000,
    ];

    // Generate 512 16-byte blocks: first 4 blocks are all special values,
    // remaining 508 blocks are pseudo-random floats covering all table indices.
    let mut seed = 0x5EED_CAFE_1234_5678u64;
    let mut next_u32 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 16) as u32
    };
    let mut inputs = [0u32; 512 * 4];
    inputs[..16].copy_from_slice(&special);
    for slot in &mut inputs[16..] {
        *slot = next_u32();
    }
    let in_bytes: Vec<u8> = inputs.iter().flat_map(|v| v.to_le_bytes()).collect();

    for (is_rsqrt, model) in [(false, p3_approx::rcp as fn(u32) -> u32), (true, p3_approx::rsqrt)] {
        let s = asm32(|c| {
            let mut top = c.create_label();
            c.mov(esi, t::DATA)?;
            c.mov(edi, t::DATA + 0x2000)?;
            c.mov(ebx, t::DATA + 0x4000)?;
            c.mov(ecx, 512)?;
            c.movaps(xmm7, xmmword_ptr(esi))?;
            c.movaps(xmm5, xmmword_ptr(esi + 16))?;
            c.movaps(xmm2, xmmword_ptr(esi + 16))?; // lanes 1..3 must survive scalar op
            c.set_label(&mut top)?;
            c.movaps(xmm1, xmmword_ptr(esi))?;
            // Set CF=1 before op and capture flags right after op.
            c.stc()?;
            if is_rsqrt {
                c.rsqrtps(xmm0, xmm1)?;
                c.rsqrtss(xmm2, dword_ptr(esi + 4))?;
                c.rsqrtss(xmm4, xmm5)?;
            } else {
                c.rcpps(xmm0, xmm1)?;
                c.rcpss(xmm2, dword_ptr(esi + 4))?;
                c.rcpss(xmm4, xmm5)?;
            }
            c.setc(al)?;
            c.add(edx, eax)?;
            c.movaps(xmmword_ptr(edi), xmm0)?;
            c.movss(dword_ptr(ebx), xmm2)?;
            c.add(esi, 16)?;
            c.add(edi, 16)?;
            c.add(ebx, 4)?;
            c.dec(ecx)?;
            c.jnz(top)?;
            c.movaps(xmmword_ptr(t::DATA + 0x5000), xmm2)?;
            c.movaps(xmmword_ptr(t::DATA + 0x5010), xmm7)
        })
        .mem(t::DATA, &in_bytes);
        let ctx = s.run(&mut cpu, ram.bytes(), &mut NoBus).unwrap();
        assert_eq!(ctx.regs.gpr[reg::EDX], 512, "CF must survive RCP/RSQRT in all 512 passes");
        for i in 0..512usize {
            for lane in 0..4usize {
                let x = inputs[i * 4 + lane];
                let got = ram.read_u32(t::DATA + 0x2000 + (i * 16 + lane * 4) as u32);
                let want = model(x);
                assert_eq!(got, want, "packed block {i} lane {lane}: in={x:#010x}");
            }
            let x1 = inputs[i * 4 + 1];
            let got_ss = ram.read_u32(t::DATA + 0x4000 + (i * 4) as u32);
            assert_eq!(got_ss, model(x1), "scalar block {i}: in={x1:#010x}");
        }
        // Upper lanes of xmm2 must still hold inputs[5..8].
        for lane in 1..4usize {
            let got = ram.read_u32(t::DATA + 0x5000 + (lane * 4) as u32);
            assert_eq!(got, inputs[4 + lane], "scalar op clobbered upper lane {lane}");
        }
        // Canary xmm7 must still hold inputs[0..4].
        for (lane, &want) in inputs.iter().take(4).enumerate() {
            let got = ram.read_u32(t::DATA + 0x5010 + (lane * 4) as u32);
            assert_eq!(got, want, "xmm7 lane {lane} changed");
        }
    }

    // Misaligned packed memory operand must still raise #GP (vector 13).
    let s_align = asm32(|c| c.rcpps(xmm0, xmmword_ptr(ebx + 4)));
    s_align.load(&mut cpu, ram.bytes());
    let mut ctx_align = s_align.context();
    assert_eq!(
        cpu.run(&mut ctx_align, &mut NoBus, RunFlags::default()),
        Exit::Exception { vector: 13, error_code: 0, address: 0 }
    );
}

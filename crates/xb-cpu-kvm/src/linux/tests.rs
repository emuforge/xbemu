//! Tests that run real guest code. Each passes with a printed note when KVM
//! is unavailable.

use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use xb_cpu::{Context, Cpu, Exit, RunFlags, reg};
use xb_types::mem::{Access, PhysMem};

use super::KvmCpu;
use super::ram::Mmap;
use crate::testing::{
    self, CODE_VA, CONTIG_VA, Harness, PAGE_A, RAM_SIZE, RETURN_VA, STACK_TOP, snippets,
};

/// The host's view of the test RAM (what `xb-mem` provides in the machine).
struct TestRam(Mmap);

impl PhysMem for TestRam {
    fn size(&self) -> u32 {
        self.0.len() as u32
    }

    fn read(&self, pa: u32, buf: &mut [u8]) -> bool {
        if pa as usize + buf.len() > self.0.len() {
            return false;
        }
        // SAFETY: in bounds (checked above); guest RAM is shared plain bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.0.as_ptr().add(pa as usize),
                buf.as_mut_ptr(),
                buf.len(),
            );
        }
        true
    }

    fn write(&self, pa: u32, data: &[u8]) -> bool {
        if pa as usize + data.len() > self.0.len() {
            return false;
        }
        // SAFETY: as for `read`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.0.as_ptr().add(pa as usize),
                data.len(),
            );
        }
        true
    }
}

/// A fresh VM over a fresh memfd, or `None` (with a note) without KVM.
fn machine() -> Option<(KvmCpu, Arc<dyn PhysMem>)> {
    if let Err(e) = KvmCpu::probe() {
        println!("skipped: KVM is not usable here ({e})");
        return None;
    }
    // SAFETY: `memfd_create` with a valid C string; the descriptor it returns
    // is owned by nothing else.
    let fd = unsafe {
        let raw = libc::memfd_create(c"xb-cpu-kvm-test".as_ptr(), libc::MFD_CLOEXEC);
        assert!(raw >= 0, "memfd_create failed");
        OwnedFd::from_raw_fd(raw)
    };
    // SAFETY: `ftruncate` on a descriptor this function owns.
    let sized = unsafe { libc::ftruncate(fd.as_raw_fd(), i64::from(RAM_SIZE)) };
    assert_eq!(sized, 0, "ftruncate failed");
    let ram = TestRam(Mmap::shared(fd.as_fd(), RAM_SIZE as usize).expect("host view"));
    let cpu = KvmCpu::new(fd.as_fd(), RAM_SIZE).expect("KVM probe passed but the VM failed");
    Some((cpu, Arc::new(ram)))
}

#[test]
fn every_shared_case_passes_on_kvm() {
    let mut failures = Vec::new();
    for case in testing::cases() {
        let Some((mut cpu, ram)) = machine() else { return };
        match testing::run_case(case, &mut cpu, ram) {
            Ok(_) => println!("ok    {}", case.name),
            Err(e) => {
                println!("FAIL  {}: {e}", case.name);
                failures.push(case.name);
            }
        }
    }
    assert!(failures.is_empty(), "failed cases: {failures:?}");
}

#[test]
fn an_exact_case_gives_the_same_outcome_on_a_second_machine() {
    for case in testing::cases().iter().filter(|c| c.exact) {
        let Some((mut cpu, ram)) = machine() else { return };
        let first = testing::run_case(case, &mut cpu, ram);
        let Some((mut cpu, ram)) = machine() else { return };
        let second = testing::run_case(case, &mut cpu, ram);
        assert_eq!(first, second, "case {}", case.name);
    }
}

#[test]
fn the_backend_is_named_kvm() {
    let Some((cpu, _)) = machine() else { return };
    assert_eq!(cpu.name(), "kvm");
}

#[test]
fn a_fault_with_an_error_code_other_than_a_page_fault_is_unwound() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    h.load(snippets::BAD_SELECTOR);
    let mut ctx = h.context();
    // #GP with the selector's index as error code; the fault is at the
    // `mov ds, eax`, five bytes in.
    assert_eq!(h.run(&mut ctx), Exit::Exception { vector: 13, error_code: 0x30, address: 0 });
    assert_eq!(ctx.regs.eip, CODE_VA + 5);
    assert_eq!(ctx.regs.gpr[reg::ESP], STACK_TOP - 16);
}

/// Dr. Muto's pixel sum, which a console runs on MMX registers: the pixel at
/// EAX plus the one at EDX, whose address is not aligned.
const PIXEL_SUM: [u8; 15] = [
    0x66, 0x0F, 0x6E, 0x00, // 66 movd mm0, [eax]
    0x66, 0x0F, 0xDC, 0x02, // 66 paddusb mm0, [edx]
    0x66, 0x0F, 0x7E, 0x00, // 66 movd [eax], mm0
    0x0F, 0x77, // emms
    0xC3,
];

#[test]
fn a_prefixed_mmx_instruction_reads_an_unaligned_operand() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    // At every offset, and where the eight bytes end at the last mapped one.
    let end = testing::LOW_END - 8;
    for pixel in (testing::DATA_VA + 0x100..testing::DATA_VA + 0x110).chain([end]) {
        h.load(&PIXEL_SUM);
        h.ram.write_u32(testing::DATA_VA, 0xFF20_8010);
        h.ram.write_u32(pixel, 0x0130_9005);
        let mut ctx = h.context();
        ctx.regs.gpr[reg::EAX] = testing::DATA_VA;
        ctx.regs.gpr[reg::EDX] = pixel;
        ctx.regs.gpr[reg::ESI] = 0x5AFE;
        ctx.regs.eflags |= xb_cpu::eflags::CF | xb_cpu::eflags::IF;
        h.run_to_return(&mut ctx).unwrap();
        assert_eq!(h.ram.read_u32(testing::DATA_VA), 0xFF50_FF15, "saturated, from {pixel:#x}");
        assert_eq!((ctx.regs.gpr[reg::EDX], ctx.regs.gpr[reg::ESI]), (pixel, 0x5AFE));
        let kept = xb_cpu::eflags::CF | xb_cpu::eflags::IF;
        assert_eq!(ctx.regs.eflags & kept, kept, "the flags are the guest's");
    }
}

#[test]
fn a_prefixed_mmx_instruction_that_differs_from_sse2_still_faults() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    h.load(&[0x66, 0x0F, 0x60, 0x02, 0xC3]); // 66 punpcklbw mm0, [edx]
    let mut ctx = h.context();
    ctx.regs.gpr[reg::EDX] = testing::DATA_VA + 1;
    assert_eq!(h.run(&mut ctx), Exit::Exception { vector: 13, error_code: 0, address: 0 });
    assert_eq!(ctx.regs.eip, CODE_VA);
}

/// Maps all of RAM where the kernel does, which the titles that edit their
/// page tables reach them through.
fn map_windows(h: &mut Harness) {
    for window in [testing::CONTIG_VA, 0xF000_0000] {
        h.cpu.map(window, 0, testing::RAM_SIZE, Access::ReadWrite);
    }
}

#[test]
fn a_title_copies_the_windows_directory_entry_for_another_view_of_ram() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    map_windows(&mut h);
    h.ram.write_u32(PAGE_A, 0x1234_5678);
    // As Hitman 2 does it, for the first 4 MiB.
    h.load(&[
        0x0F, 0x20, 0xD8, // mov eax, cr3
        0x25, 0x00, 0xF0, 0xFF, 0xFF, // and eax, 0xfffff000
        0x0D, 0x00, 0x00, 0x00, 0x80, // or eax, 0x80000000
        0x8B, 0x88, 0x00, 0x08, 0x00, 0x00, // mov ecx, [eax+0x800]
        0x83, 0xE1, 0xEF, // and ecx, ~0x10
        0x89, 0x88, 0x80, 0x00, 0x00, 0x00, // mov [eax+0x80], ecx
        0x89, 0x88, 0x80, 0x08, 0x00, 0x00, // mov [eax+0x880], ecx
        0x8B, 0x1E, // mov ebx, [esi]
        0x89, 0x1F, // mov [edi], ebx
        0xC3,
    ]);
    let mut ctx = h.context();
    ctx.regs.gpr[reg::ESI] = 0x0800_0000 + PAGE_A;
    ctx.regs.gpr[reg::EDI] = 0x8800_0000 + PAGE_A + 4;
    h.run_to_return(&mut ctx).unwrap();
    assert_eq!(ctx.regs.gpr[reg::ECX] & 0xFFC0_0083, 0x83, "4 MiB at 0, present and writable");
    assert_eq!(h.ram.read_u32(PAGE_A + 4), 0x1234_5678);
    assert_eq!(h.ram.read_u32(0xF000 + 0x80), 0, "the host's RAM has another page there");
}

#[test]
fn a_reset_forgets_the_directory_entries_and_the_handlers_of_a_title() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    map_windows(&mut h);
    let tables = h.cpu.title_tables().expect("KVM follows a title's tables");
    assert!(!tables.are_edited() && tables.page_fault_handler().is_none());
    // As Fable: SIDT, then its own handler in the gate of vector 14, and a
    // directory entry.
    h.load(&[
        0x83, 0xEC, 0x08, // sub esp, 8
        0x0F, 0x01, 0x0C, 0x24, // sidt [esp]
        0x8B, 0x44, 0x24, 0x02, // mov eax, [esp+2]
        0x83, 0xC4, 0x08, // add esp, 8
        0x66, 0xC7, 0x40, 0x70, 0x34, 0x12, // mov word [eax+0x70], 0x1234
        0x66, 0xC7, 0x40, 0x76, 0x01, 0x00, // mov word [eax+0x76], 1
        0x0F, 0x20, 0xD8, // mov eax, cr3
        0x0D, 0x00, 0x00, 0x00, 0x80, // or eax, 0x80000000
        0x89, 0x90, 0x00, 0x02, 0x00, 0x00, // mov [eax+0x200], edx
        0xC3,
    ]);
    let mut ctx = h.context();
    ctx.regs.gpr[reg::EDX] = PAGE_A | 3;
    h.run_to_return(&mut ctx).unwrap();
    assert_eq!(tables.page_fault_handler(), Some(0x0001_1234));
    assert_eq!(tables.directory_entry(0x80).map(|e| e & !0x60), Some(PAGE_A | 3));
    assert!(tables.are_edited());

    h.cpu.reset_tables();
    h.load(&[0x8B, 0x1E, 0xC3]); // mov ebx, [esi]
    h.restart(&mut ctx);
    ctx.regs.gpr[reg::ESI] = testing::UNMAPPED_VA;
    let exit = h.run(&mut ctx);
    assert!(matches!(exit, Exit::Exception { vector: 14, .. }), "the backend's gate: {exit:?}");
    assert!(!tables.are_edited() && tables.directory_entry(0x80).is_none());
}

#[test]
fn a_directory_entry_of_the_backend_s_comes_back_when_a_title_clears_it() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    map_windows(&mut h);
    // Clears the trap range's entry and flushes the TLB. The return goes
    // there, as Hitman 2's next kernel call did.
    let entry = 0x8000_F000 + (testing::TRAP_VA >> 22) * 4;
    let [a, b, c, d] = entry.to_le_bytes();
    let clear = [0xC7, 0x05, a, b, c, d, 0, 0, 0, 0]; // mov dword [entry], 0
    let flush = [0x0F, 0x20, 0xD8, 0x0F, 0x22, 0xD8, 0xC3]; // mov eax, cr3; mov cr3, eax
    h.load(&[&clear[..], &flush[..]].concat());
    let mut ctx = h.context();
    h.run_to_return(&mut ctx).unwrap();
    assert_eq!(ctx.regs.eip, RETURN_VA);
}

#[test]
fn a_title_adds_a_page_table_and_sees_it_through_the_self_map() {
    const TABLE: u32 = testing::PAGE_B;
    const VIEW: u32 = 0x2000_0000;
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    map_windows(&mut h);
    h.ram.write_u32(TABLE + 4, PAGE_A | 3); // its second page
    h.ram.write_u32(PAGE_A, 0xCAFE_F00D);
    // As Fable does it, through the other window, with the TLB flushed.
    h.load(&[
        0x0F, 0x20, 0xD8, // mov eax, cr3
        0x25, 0x00, 0xF0, 0xFF, 0xFF, // and eax, 0xfffff000
        0x0D, 0x00, 0x00, 0x00, 0xF0, // or eax, 0xf0000000
        0x89, 0x90, 0x00, 0x02, 0x00, 0x00, // mov [eax+0x200], edx
        0x0F, 0x20, 0xD8, // mov eax, cr3
        0x0F, 0x22, 0xD8, // mov cr3, eax
        0x8B, 0x1E, // mov ebx, [esi]
        0x8B, 0x0F, // mov ecx, [edi]
        0xC3,
    ]);
    let mut ctx = h.context();
    ctx.regs.gpr[reg::EDX] = TABLE | 3;
    ctx.regs.gpr[reg::ESI] = VIEW + 0x1000;
    ctx.regs.gpr[reg::EDI] = 0xC000_0000 + ((VIEW + 0x1000) >> 12) * 4;
    h.run_to_return(&mut ctx).unwrap();
    assert_eq!(ctx.regs.gpr[reg::EBX], 0xCAFE_F00D);
    assert_eq!(ctx.regs.gpr[reg::ECX] & !0x60, PAGE_A | 3, "its entry, through the self-map");

    // A write-tracking fault through the title's table is found.
    let seen = testing::tracking_handler(&mut h);
    h.cpu.protector().protect(PAGE_A, 0x1000, Access::Read);
    h.load(&[0x89, 0x1E, 0xC3]); // mov [esi], ebx
    h.restart(&mut ctx);
    ctx.regs.gpr[reg::ESI] = VIEW + 0x1000;
    ctx.regs.gpr[reg::EBX] = 7;
    h.run_to_return(&mut ctx).unwrap();
    assert_eq!(h.ram.read_u32(PAGE_A), 7);
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen, [(Some(PAGE_A), true)]);
}

#[test]
fn a_page_taken_from_the_window_is_gone_though_the_rest_was_one_entry() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    map_windows(&mut h);
    h.load(&[0x8B, 0x1E, 0x8B, 0x0F, 0xC3]); // mov ebx, [esi]; mov ecx, [edi]
    h.ram.write_u32(PAGE_A, 5);
    let mut ctx = h.context();
    ctx.regs.gpr[reg::ESI] = testing::CONTIG_VA + PAGE_A;
    ctx.regs.gpr[reg::EDI] = testing::CONTIG_VA + PAGE_A;
    h.run_to_return(&mut ctx).unwrap();
    assert_eq!(ctx.regs.gpr[reg::EBX], 5);

    h.cpu.unmap(testing::CONTIG_VA + PAGE_A, 0x1000);
    h.restart(&mut ctx);
    ctx.regs.gpr[reg::ESI] = testing::CONTIG_VA + PAGE_A + 0x1000;
    ctx.regs.gpr[reg::EDI] = testing::CONTIG_VA + PAGE_A;
    let gone = Exit::Exception { vector: 14, error_code: 0, address: testing::CONTIG_VA + PAGE_A };
    assert_eq!(h.run(&mut ctx), gone);
    assert_eq!(ctx.regs.eip, CODE_VA + 2, "the page beside it is still there");
}

#[test]
fn reloading_fs_keeps_the_base() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    h.ram.write_u32(PAGE_A + 0x28, 0x1234_5678);
    h.load(snippets::FS_RELOAD);
    let mut ctx = h.context();
    ctx.regs.fs_base = CONTIG_VA + PAGE_A;
    h.run_to_return(&mut ctx).unwrap();
    assert_eq!(ctx.regs.gpr[reg::EAX], 0x1234_5678);
}

#[test]
fn an_exception_on_an_unusable_stack_is_fatal_and_the_cpu_recovers() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    h.load(snippets::UD2);
    let mut ctx = h.context();
    ctx.regs.gpr[reg::ESP] = testing::UNMAPPED_VA + 0x100;
    ctx.regs.gpr[reg::EBX] = 0xB0B0_B0B0;
    let exit = h.run(&mut ctx);
    let Exit::Fatal(text) = &exit else { panic!("expected a fatal exit, got {exit:?}") };
    println!("double fault text: {text}");
    assert!(text.contains("double fault"), "{text}");
    assert!(text.contains(&format!("{:#010x}", testing::UNMAPPED_VA + 0x100)), "{text}");
    // The context shows where the guest died.
    assert_eq!(ctx.regs.eip, CODE_VA);
    assert_eq!(ctx.regs.gpr[reg::EBX], 0xB0B0_B0B0);

    // The vCPU is rebuilt: ordinary code, exceptions and FS still work.
    h.load(snippets::DIVIDE);
    let mut ctx = h.context();
    assert_eq!(h.run(&mut ctx), Exit::Exception { vector: 0, error_code: 0, address: 0 });
    h.load(snippets::ARITH);
    let mut ctx = h.context();
    h.run_to_return(&mut ctx).unwrap();
    assert_eq!(ctx.regs.gpr[reg::EAX], 5050 * 3 - 7);
    // And a second double fault is reported the same way.
    h.load(snippets::UD2);
    let mut ctx = h.context();
    ctx.regs.gpr[reg::ESP] = testing::UNMAPPED_VA + 0x100;
    assert!(matches!(h.run(&mut ctx), Exit::Fatal(_)));
}

#[test]
fn mapping_over_the_reserved_pages_is_refused_and_the_guest_still_runs() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    h.cpu.map(super::SYSTEM_VA - 0x1000, PAGE_A, 0x5000, Access::ReadWrite);
    h.cpu.unmap(super::SYSTEM_VA, super::SYSTEM_VA_LEN);
    h.load(snippets::DIVIDE);
    let mut ctx = h.context();
    assert_eq!(h.run(&mut ctx), Exit::Exception { vector: 0, error_code: 0, address: 0 });
}

#[test]
fn kicks_are_never_lost_or_duplicated_under_load() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    h.load(snippets::SPIN);
    let mut ctx = h.context();
    let kicker = h.cpu.kicker();
    let stop = Arc::new(AtomicBool::new(false));
    let kicks = Arc::new(std::sync::atomic::AtomicU32::new(0));
    // One kick per observed `Kicked`: the kicking thread waits for the CPU
    // thread to acknowledge before it sends the next, at random offsets into
    // and around `run`.
    let acked = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let other = {
        let (stop, kicks, acked) = (Arc::clone(&stop), Arc::clone(&kicks), Arc::clone(&acked));
        std::thread::spawn(move || {
            let mut spin = 1u32;
            while !stop.load(Ordering::SeqCst) {
                for _ in 0..spin % 2000 {
                    std::hint::spin_loop();
                }
                spin = spin.wrapping_mul(1_103_515_245).wrapping_add(12345);
                let n = kicks.fetch_add(1, Ordering::SeqCst) + 1;
                kicker.kick();
                while acked.load(Ordering::SeqCst) < n && !stop.load(Ordering::SeqCst) {
                    std::hint::spin_loop();
                }
            }
        })
    };
    for _ in 0..20_000 {
        // Every run must end with exactly the kick that was sent for it.
        assert_eq!(h.cpu.run(&mut ctx, &mut h.bus, RunFlags::default()), Exit::Kicked);
        assert_eq!(ctx.regs.eip, CODE_VA);
        acked.fetch_add(1, Ordering::SeqCst);
    }
    stop.store(true, Ordering::SeqCst);
    other.join().unwrap();
    let (sent, seen) = (kicks.load(Ordering::SeqCst), acked.load(Ordering::SeqCst));
    assert!(sent == seen || sent == seen + 1, "sent {sent} kicks, saw {seen}");
}

#[test]
fn a_kick_while_a_stub_runs_still_ends_the_run() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    h.load(snippets::SPIN);
    let mut ctx = h.context();
    let kicker = h.cpu.kicker();
    let (go, round) = std::sync::mpsc::channel::<u32>();
    let (late, saved) = std::sync::mpsc::channel::<()>();
    let other = std::thread::spawn(move || {
        // At a moment a little later each round, so that some kicks come
        // while the TLB is flushed. One that is lost is made up for, so that
        // the test fails instead of going on forever.
        while let Ok(n) = round.recv() {
            for _ in 0..n % 4000 {
                std::hint::spin_loop();
            }
            kicker.kick();
            if saved.recv_timeout(Duration::from_secs(2)).is_err() {
                kicker.kick();
                return Some(n);
            }
        }
        None
    });
    for n in 0..4000 {
        // A mapping that changes: the next run starts with a flush.
        let page = if n % 2 == 0 { PAGE_A } else { testing::PAGE_B };
        h.cpu.map(testing::UNMAPPED_VA, page, 0x1000, Access::ReadWrite);
        if go.send(n).is_err() {
            break;
        }
        assert_eq!(h.cpu.run(&mut ctx, &mut h.bus, RunFlags::default()), Exit::Kicked);
        let _ = late.send(());
    }
    drop(go);
    assert_eq!(other.join().unwrap(), None, "a kick was lost in this round");
}

#[test]
fn a_kick_from_a_bus_handler_ends_the_run_after_the_access() {
    struct KickingBus(xb_cpu::Kicker, u32);
    impl xb_cpu::Bus for KickingBus {
        fn mmio_read(&mut self, _: u32, _: u8) -> u32 {
            0
        }
        fn mmio_write(&mut self, _: u32, _: u8, _: u32) {}
        fn io_read(&mut self, _: u16, _: u8) -> u32 {
            0
        }
        fn io_write(&mut self, _: u16, _: u8, _: u32) {
            self.1 += 1;
            if self.1 == 1 {
                self.0.kick();
            }
        }
        fn page_fault(&mut self, _: u32, _: Option<u32>, _: bool) -> xb_cpu::FaultAction {
            xb_cpu::FaultAction::Raise
        }
        fn tsc(&mut self) -> u64 {
            0
        }
    }
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    h.load(snippets::PORT_IO);
    let mut ctx = h.context();
    let mut bus = KickingBus(h.cpu.kicker(), 0);
    // A device raised an interrupt from its register handler: the `out`
    // completes, then the run ends.
    assert_eq!(h.cpu.run(&mut ctx, &mut bus, RunFlags::default()), Exit::Kicked);
    assert_eq!(ctx.regs.eip, CODE_VA + 4, "stopped right after the first out");
    assert_eq!(h.cpu.run(&mut ctx, &mut bus, RunFlags::default()), Exit::Trap);
    assert_eq!(ctx.regs.eip, RETURN_VA);
    assert_eq!(bus.1, 3);
}

#[test]
fn protect_is_cheap_and_faults_cost_what_is_reported() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    let protector = h.cpu.protector();
    let rounds = 20_000u32;
    let started = std::time::Instant::now();
    for _ in 0..rounds {
        protector.protect(PAGE_A, 0x1000, Access::Read);
        protector.protect(PAGE_A, 0x1000, Access::ReadWrite);
    }
    println!(
        "protect + unprotect of one page, guest stopped: {:?} per pair",
        started.elapsed() / rounds
    );
    let started = std::time::Instant::now();
    for _ in 0..rounds {
        protector.protect(PAGE_A, 0x1000, Access::ReadWrite);
    }
    println!("protect with nothing to change: {:?}", started.elapsed() / rounds);

    // A full write-tracking fault: protect, guest write, handler, retry.
    let reopen = Arc::clone(&protector);
    h.bus.on_fault = Some(Box::new(move |_, pa, _| {
        reopen.protect(pa.unwrap() & !0xFFF, 0x1000, Access::ReadWrite);
        xb_cpu::FaultAction::Retry
    }));
    h.load(snippets::STORE);
    let mut ctx = h.context();
    ctx.regs.gpr[reg::EDI] = CONTIG_VA + PAGE_A;
    h.run_to_return(&mut ctx).unwrap();
    let plain = {
        let started = std::time::Instant::now();
        for _ in 0..2000 {
            h.restart(&mut ctx);
            h.run_to_return(&mut ctx).unwrap();
        }
        started.elapsed() / 2000
    };
    let started = std::time::Instant::now();
    for _ in 0..2000 {
        protector.protect(PAGE_A, 0x1000, Access::Read);
        h.restart(&mut ctx);
        h.run_to_return(&mut ctx).unwrap();
    }
    let tracked = started.elapsed() / 2000;
    println!("run of a one-store snippet: {plain:?}; with a write-tracking fault: {tracked:?}");

    // `protect` from another thread while the guest runs: each call that
    // takes access away interrupts the vCPU to flush its TLB.
    h.bus.on_fault = None;
    h.ram.write_u32(testing::DATA_VA, 0);
    h.load(snippets::COUNT);
    let mut ctx = h.context();
    ctx.regs.gpr[reg::EDI] = CONTIG_VA + PAGE_A;
    ctx.regs.gpr[reg::ESI] = testing::DATA_VA;
    let ram = Arc::clone(&h.ram);
    let other = std::thread::spawn(move || {
        while ram.read_u32(PAGE_A) < 1000 {
            std::hint::spin_loop();
        }
        let started = std::time::Instant::now();
        for _ in 0..rounds {
            protector.protect(testing::PAGE_B, 0x1000, Access::Read);
            protector.protect(testing::PAGE_B, 0x1000, Access::ReadWrite);
        }
        let per_pair = started.elapsed() / rounds;
        ram.write_u32(testing::DATA_VA, 1);
        per_pair
    });
    h.run_to_return(&mut ctx).unwrap();
    println!(
        "protect + unprotect of one page, guest running: {:?} per pair",
        other.join().unwrap()
    );
}

#[test]
fn report_the_cost_of_a_trap_exit_and_of_a_thread_switch() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    // Warm up, then measure.
    testing::bench_trap_round_trip(&mut h, 2000).unwrap();
    let trap = testing::bench_trap_round_trip(&mut h, 200_000).unwrap();
    let switch = testing::bench_thread_switch(&mut h, 200_000).unwrap();
    println!("trap round trip: {} ns", trap.as_nanos());
    println!("trap round trip with a thread switch: {} ns", switch.as_nanos());
    assert!(trap < Duration::from_micros(200), "a trap round trip took {trap:?}");
}

#[test]
fn run_leaves_a_context_it_did_not_enter_untouched() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    h.load(snippets::SPIN);
    let mut ctx: Context = h.context();
    ctx.fx.0[200] = 0x5A;
    let before = (ctx.regs, ctx.fx.0);
    h.cpu.kicker().kick();
    assert_eq!(h.run(&mut ctx), Exit::Kicked);
    assert!(before == (ctx.regs, ctx.fx.0));
}

fn faults_of(seen: &testing::FaultRecord) -> Vec<(Option<u32>, bool)> {
    std::mem::take(&mut *seen.lock().unwrap())
}

#[test]
fn an_exception_frame_can_be_pushed_onto_a_protected_stack_page() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    let seen = testing::tracking_handler(&mut h);
    let stack_page = STACK_TOP - 0x1000;
    h.load(snippets::DIVIDE);
    let mut ctx = h.context();
    h.cpu.protector().protect(stack_page, 0x1000, Access::Read);
    // The processor's own push of the frame faults in KVM, is resolved
    // through the bus and the delivery is repeated.
    assert_eq!(h.run(&mut ctx), Exit::Exception { vector: 0, error_code: 0, address: 0 });
    assert_eq!(ctx.regs.eip, CODE_VA + 9);
    assert_eq!(ctx.regs.gpr[reg::ESP], STACK_TOP - 16);
    assert_eq!(faults_of(&seen), [(Some(stack_page), true)]);
}

#[test]
fn an_emulated_instruction_reaches_the_fault_handler_for_protected_ram() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    let seen = testing::tracking_handler(&mut h);
    let protector = h.cpu.protector();

    // Device to RAM: KVM's emulator performs the store.
    protector.protect(PAGE_A, 0x1000, Access::Read);
    h.load(snippets::MMIO_REP_IN);
    let mut ctx = h.context();
    ctx.regs.gpr[reg::EDI] = CONTIG_VA + PAGE_A + 0x20;
    h.run_to_return(&mut ctx).unwrap();
    assert_eq!(faults_of(&seen), [(Some(PAGE_A), true)]);
    for i in 0..3 {
        let want = testing::device_value(testing::MMIO_VA + 0x200 + 4 * i, 4);
        assert_eq!(h.ram.read_u32(PAGE_A + 0x20 + 4 * i), want);
    }

    // RAM to device: the emulator performs the load.
    h.ram.write_u32(PAGE_A + 0x40, 0x0A0B_0C0D);
    protector.protect(PAGE_A, 0x1000, Access::None);
    h.bus.events.clear();
    h.load(snippets::MMIO_REP);
    h.restart(&mut ctx);
    ctx.regs.gpr[reg::ESI] = CONTIG_VA + PAGE_A + 0x40;
    h.run_to_return(&mut ctx).unwrap();
    assert_eq!(faults_of(&seen), [(Some(PAGE_A), false)]);
    assert_eq!(
        h.bus.events[0],
        testing::BusEvent::MmioWrite { pa: testing::MMIO_VA + 0x100, size: 4, value: 0x0A0B_0C0D }
    );
}

#[test]
fn a_protected_page_the_decoder_cannot_name_is_still_reported() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    let seen = testing::tracking_handler(&mut h);
    let protector = h.cpu.protector();
    // `enter 8, 2` reads [ebp - 4], an operand the decoder does not model.
    // A second protected page stands for the rest of the tracker's set.
    protector.protect(PAGE_A, 0x1000, Access::None);
    protector.protect(testing::PAGE_B, 0x1000, Access::Read);
    h.load(snippets::ENTER_NESTED);
    let mut ctx = h.context();
    ctx.regs.gpr[reg::EBP] = CONTIG_VA + PAGE_A + 0x100;
    h.run_to_return(&mut ctx).unwrap();
    assert_eq!(ctx.regs.gpr[reg::EBP], CONTIG_VA + PAGE_A + 0x100);
    // Every protected page was reported: more than was touched, never less.
    assert_eq!(faults_of(&seen), [(Some(PAGE_A), false), (Some(testing::PAGE_B), true)]);
}

#[test]
fn a_cpu_created_on_one_thread_runs_on_another() {
    let Some((mut cpu, ram)) = machine() else { return };
    let cpu = std::thread::spawn(move || {
        let mut h = Harness::new(&mut cpu, ram);
        h.load(snippets::ARITH);
        let mut ctx = h.context();
        h.run_to_return(&mut ctx).unwrap();
        // A kick aimed at this thread's run must not outlive the thread.
        h.cpu.kicker().kick();
        cpu
    })
    .join()
    .unwrap();
    let mut cpu = cpu;
    let mut ctx = Context::default();
    let mut bus = TestBusStub;
    assert_eq!(cpu.run(&mut ctx, &mut bus, RunFlags::default()), Exit::Kicked);
    ctx.regs.eip = testing::TRAP_VA + 8;
    assert_eq!(cpu.run(&mut ctx, &mut bus, RunFlags::default()), Exit::Trap);
}

/// A bus for runs that must not reach it.
struct TestBusStub;

impl xb_cpu::Bus for TestBusStub {
    fn mmio_read(&mut self, pa: u32, _: u8) -> u32 {
        panic!("unexpected device read at {pa:#x}")
    }
    fn mmio_write(&mut self, pa: u32, _: u8, _: u32) {
        panic!("unexpected device write at {pa:#x}")
    }
    fn io_read(&mut self, port: u16, _: u8) -> u32 {
        panic!("unexpected port read {port:#x}")
    }
    fn io_write(&mut self, port: u16, _: u8, _: u32) {
        panic!("unexpected port write {port:#x}")
    }
    fn page_fault(&mut self, _: u32, _: Option<u32>, _: bool) -> xb_cpu::FaultAction {
        xb_cpu::FaultAction::Raise
    }
    fn tsc(&mut self) -> u64 {
        0
    }
}

#[test]
fn a_triple_fault_is_fatal_and_the_cpu_recovers() {
    let Some((mut cpu, ram)) = machine() else { return };
    let mut h = Harness::new(&mut cpu, ram);
    // An empty IDT: #UD cannot be delivered, nor can the double fault.
    h.ram.write(testing::DATA_VA, &[0; 6]);
    h.load(snippets::LIDT_UD2);
    let mut ctx = h.context();
    ctx.regs.gpr[reg::ESI] = testing::DATA_VA;
    let before = ctx.regs;
    let exit = h.run(&mut ctx);
    let Exit::Fatal(text) = &exit else { panic!("expected a fatal exit, got {exit:?}") };
    println!("triple fault text: {text}");
    assert!(text.contains("triple fault"), "{text}");
    assert!(ctx.regs == before, "the context keeps its state on entry");

    // The environment (including the IDT) is rebuilt for the next run.
    h.load(snippets::DIVIDE);
    let mut ctx = h.context();
    assert_eq!(h.run(&mut ctx), Exit::Exception { vector: 0, error_code: 0, address: 0 });
    assert_eq!(ctx.regs.eip, CODE_VA + 9);
}

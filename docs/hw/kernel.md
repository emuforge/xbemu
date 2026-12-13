# Kernel runtime (`xb-kernel`)

`crates/xb-kernel` (`#![forbid(unsafe_code)]`) reimplements `xboxkrnl.exe` on the host. Titles
invoke kernel services by calling through their patched import thunk table into the reserved trap
range (`0x8FF0_0000..0x8FF0_1000`); the full guest-memory layout, trap sentinel table, and
ordinal-by-ordinal export list are in [Kernel exports](kernel-exports.md). This page explains the
runtime subsystems behind those exports.

Sources: public nxdk kernel definitions (`xboxkrnl.exe.def`, `xboxkrnl.h`, CC0-1.0) and the
reference emulator (xbased). No retail Xbox kernel binary or encrypted firmware is dumped,
watched, disassembled, or bundled.

## Module map

| Module(s) | Responsibility |
|---|---|
| `loader.rs` | XBE loading, preload-only section backing, thunk patching, boot and `XLaunchNewImage` state |
| `kernel.rs`, `run.rs`, `exports.rs`, `fast.rs` | Main `Kernel::run` loop, `O(1)` ordinal dispatch, 20 guest-code fast stubs, callouts, fatal dump |
| `ps.rs` | Guest threads (`KTHREAD`/`ETHREAD`/`KPROCESS`), KPCR (`fs:`), priority round-robin scheduler |
| `ke.rs`, `timer.rs`, `intr.rs`, `apc.rs` | Dispatcher objects (events, semaphores, mutants, timers), waits, IRQL, DPCs, hardware ISRs, APCs |
| `seh.rs` | Structured exception handling (`RtlRaiseException`, `RtlUnwind`, nested/collided frames) |
| `mm.rs`, `ob.rs`, `pool.rs`, `paging.rs` | Virtual/contiguous/system memory, object handles, relocatable kernel pool, title-owned page tables |
| `ex.rs`, `rtl.rs`, `xc.rs`, `xc_crypto.rs` | EEPROM non-volatile settings, AV/HAL exports, runtime library, RC4/SHA-1/HMAC/RSA crypto |
| `io/` (`disc.rs`, `disk.rs`, `saved.rs`, `worker.rs`) | File/directory objects over `xb-fs`, async I/O worker pool, cache-partition savestate snapshots |
| `clock.rs`, `spin.rs` | `GuestClock` seqlock, adaptive `xb-clock` thread, inductive wait-loop prover |
| `fixups.rs` | Load-time patch for DirectSound's GP-DSP mailbox spin loop |

## Execution loop, interrupts, and IRQL

`Kernel::run` runs on the single `guest-cpu` thread:

1. Synchronize any queued `AddressSpace` page-table updates to the CPU backend (`Mapper`) and
   report freed physical pages via `Platform::ram_freed`.
2. Check pending pause/stop requests (`RunControl`), completed async I/O jobs, due kernel timers,
   and queued DPCs/APCs.
3. If an `IrqHub` line is asserted and the running thread has `IF = 1` and `IRQL < DIRQL`, build
   a call frame on the guest stack invoking the connected ISR with return address `TRAP_VA + 0x3FC`.
   If `IF = 0`, enter `Cpu::run` with `RunFlags::exit_when_interruptible`.
4. Run the highest-priority ready guest thread (`ps.rs`). When `Cpu::run` returns:
   - `Exit::Trap`: dispatch export `ordinal` (`TRAP_VA + 1..=378`), handle a callout return
     sentinel (`0x3F7..0x3FF`), or invoke `Platform::apu_mailbox_wait` (`0x3F5`).
   - `Exit::Kicked`: process interrupts, I/O completions, timer expirations, quantum expiry, or run
     the wait-loop prover (`spin.rs`) when a thread was preempted by the clock tick.
   - `Exit::Halt`: sleep on the host until the next timer deadline, interrupt, or wake event.
   - `Exit::Exception`: deliver via title page-fault handler (vector 14 if installed) or x86 SEH
     (`seh.rs`); unhandled faults produce a `FatalReport` with registers, recent kernel calls, and
     all thread states.

### Guest-code fast paths (`fast.rs`)

Twenty high-frequency exports (including `RtlEnterCriticalSection`, `RtlLeaveCriticalSection`,
`KfRaiseIrql`, `KfLowerIrql`, and interlocked list/arithmetic ops) point to compact x86 stubs in
the kernel area (`0x8002_2000`). The uncontended path finishes entirely inside guest code (for
example, `KfLowerIrql` checks `fs:[0x800]` for queued DPCs) and jumps to `TRAP_VA + ordinal` only
on contention, wakeup, or pending DPC delivery.

## Threads, synchronization, and SEH

- **Scheduler (`ps.rs`):** Single-CPU strict priority scheduler (`0..31`) matching NT/Xbox
  `KTHREAD` (`0x110` bytes), `ETHREAD` (`0x140` bytes), `KPROCESS` (`0x1C` bytes), and KPCR
  (`fs_base = 0x8002_0000`). Within a priority level, threads run FIFO until blocked, preempted, or
  their quantum expires (`XSetProcessQuantumLength`).
- **Dispatcher objects (`ke.rs`, `timer.rs`, `apc.rs`):** Supports notification and
  synchronization events, semaphores, mutants (recursive ownership and abandonment), timers
  (one-shot and periodic with optional DPCs), I/O completion ports, and `KeWaitForSingleObject` /
  `KeWaitForMultipleObjects` (`WaitAll` and `WaitAny`).
- **SEH (`seh.rs`):** Walks the guest's `fs:[0]` registration chain one handler at a time by
  pushing a guest call frame returning to sentinel `TRAP_VA + 0x3F9`, wrapping each call with the
  kernel's own registration frame (`0x3F8` nested dispatch, `0x3F7` collided unwind) matching NT's
  `RtlpExecuteHandler2`. C++ `catch` blocks that jump directly to a continuation without returning
  clean up stale SEH levels below the new `ESP`.

## Memory management and title-owned page tables

- **All host accesses go through `gm.rs`:** `xb-kernel` never holds raw host pointers into guest
  RAM. Every guest memory read/write translates through `AddressSpace`, notifies `WriteTracker`
  (`host_store` / `host_load`), and turns unmapped accesses inside kernel calls into structured
  access-violation faults rather than host panics.
- **Virtual, contiguous, and pool memory (`mm.rs`, `pool.rs`):**
  - `NtAllocateVirtualMemory` manages 64 KiB-grained regions in `0x0001_0000..0x7FFE_0000` with
    separate reserve/commit states.
  - `MmAllocateContiguousMemory` / `MmAllocateContiguousMemoryEx` allocate physically contiguous
    pages in `0x8000_0000 + pa`, compacting/relocating movable virtual pages and pool chunks if
    needed.
  - Kernel pool (`ExAllocatePool` / `ExAllocatePoolWithTag`) uses an initial 64 KiB chunk at
    `0x8005_0000` and allocates further 64 KiB chunks at `0xE800_0000..0xF000_0000` whose physical
    pages relocate cleanly out of contiguous allocations' way.
- **Title-owned page tables (`paging.rs`):** Some titles inspect or edit their own x86 page
  directory or install a custom page-fault handler in the IDT (for demand paging or alternate RAM
  aliases). When a kernel call hits an unmapped address on such a title, `paging.rs` mirrors
  changed entries from the title's page directory into `AddressSpace` (and invokes the title's
  vector-14 handler if needed) before retrying the kernel call.

## XBE loading and warm restarts (`XLaunchNewImage`)

- **Demand section backing (`loader.rs`):** Only XBE headers and sections marked `SECTION_PRELOAD`
  receive physical RAM at boot. Non-preloaded sections reserve virtual address space only and are
  backed on demand by `XeLoadSection` and released by `XeUnloadSection` (matching real hardware so
  titles with dozens of overlay sections do not exhaust 64 MiB RAM).
- **Warm restarts (`XLaunchNewImage`):** Stores the target XBE path and 3 KiB `LAUNCH_DATA_PAGE`,
  preserves allocations tagged via `MmPersistContiguousMemory` (and GPU writeback memory), and
  signals `TitleExit::Relaunch` so `xb-core` boots the target executable in the same process. An
  unresponsive restart loop (more than 8 restarts within 3 seconds each without showing a picture)
  ends cleanly with `CoreState::Relaunched`.

## Guest clock, wait-loop prover, and fixups

- **`GuestClock` (`clock.rs`):** Tracks host monotonic nanoseconds minus paused intervals and GPU
  holds longer than 8 ms (`HOLD_RUN_NS`), published via a lock-free seqlock. `xb-clock` ticks at
  1 ms (`CLOCK_PERIOD_NS`) while active and sleeps longer when idle or inside proven wait loops.
- **Inductive wait-loop prover (`spin.rs`):** When a thread is preempted while spinning on memory
  or a clock (`KeQueryPerformanceCounter` / `RDTSC`), the prover verifies that the loop has no
  visible side effects outside scratch/write-only clock stores and sleeps on the host until an
  interrupt, wakeup, or computed clock deadline ([Performance](../performance.md#inductive-wait-loop-proving-xb-kernelsrcspinrs)).
- **DirectSound mailbox fixup (`fixups.rs`):** Scans loaded XBE code sections once at load for the
  standard XDK DirectSound GP-DSP mailbox spin (`add eax, 0x800; cmp dword [eax+0x10], 0; jne $-6`)
  and redirects it to a stub calling `TRAP_VA + 0x3F5`, which invokes `Apu::mailbox_wait` so the
  audio thread does not starve lower-priority game threads.

## EEPROM and crypto (`ex.rs`, `xc.rs`, `xc_crypto.rs`)

- **EEPROM (`eeprom.bin`):** Generated automatically beside `hdd/` on first boot with valid
  checksums, region/video/widescreen/PAL-60 flags from settings, and host/configured time zone
  (including DST rules). Served via `ExQueryNonVolatileSetting` and `ExSaveNonVolatileSetting`.
- **Crypto (`Xc*`):** Implements RC4, SHA-1, HMAC-SHA1, DES/3DES, and RSA public-key primitives
  (`XcModExp`, `XcVerifyPKCS1Signature`) used for title save signing (`XboxHDKey`,
  `XboxSignatureKey`, `XboxAlternateSignatureKeys`) and XBE verification.

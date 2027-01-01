# The x86-64 translator (`xb-cpu-x64`)

`X64Cpu` runs x86-32 guest code by translating it block by block into x86-64 host code executing
in the emulator's own process. It is the default CPU backend on Linux x86-64 (KVM is a developer
option, [KVM backend](cpu-kvm.md)). Because guest and host share the x86 instruction family,
instructions are not lowered to an intermediate IR: `iced-x86` decodes 32-bit guest instructions
and re-encodes them for 64-bit mode so the host CPU computes results, flags, and x87/MMX/SSE
natively.

Source map (`crates/xb-cpu-x64/src/`): `translate.rs` (instruction translation), `stubs.rs`
(entry, exit, dispatcher, inline RDTSC), `cache.rs` (blocks, chaining, invalidation), `sites.rs`
(direct MMIO site cache), `cpu.rs` (run loop, faults, Rust-emulated instructions), `mem.rs`
(guest address space and `PageProtector`), `host/linux.rs` (mmap, zero-base reservation, signal
handling, GS base).

## Guest memory and zero-base mode

The guest's 4 GiB virtual address space is a `PROT_NONE` reservation in the host (with 1 MiB
guard regions). `Mapper::map` maps views of `xb-mem`'s shared RAM descriptor into the reservation;
`unmap` and `map_mmio` leave those pages inaccessible.

- **Zero-base mode (Linux default when available):** `GuestSpace::new` tries to reserve
  `[0x10000, 4 GiB)` starting at host virtual address `0` (leaving the bottom 64 KiB unmapped so
  null-pointer accesses fault cleanly). When zero-base succeeds, `R8 = 0` and translated guest
  memory operands need no `GS` segment prefix at all.
- **4 GiB-aligned `GS` fallback:** If address 0 cannot be reserved, the reservation sits at a
  4 GiB-aligned host base stored in `R8` and loaded into `GS` (via `WRGSBASE` on Linux 5.9+ with
  `FSGSBASE`, or `arch_prctl(ARCH_SET_GS)` otherwise, skipped whenever `GS` already holds the
  expected base). Translated memory operands use `gs:[addr32]`, preserving exact 32-bit wrapping.

The host protection of every mapped RAM view is the strictest of three inputs: the kernel's page
table (`Mapper::map`), GPU write tracking (`PageProtector::protect`, applied synchronously across
every view of a physical page), and the translator's own write protection of physical pages
containing translated code. `mem.rs` maintains a lock-free PTE lookup alongside the per-physical
reverse view list. Heavy write tracking can split host VMAs toward Linux's `vm.max_map_count`.

## Registers and flags

| Host register | Guest role |
|---|---|
| `RAX RCX RDX RBX RBP RSI RDI` | Guest integer registers of the same name (upper 32 bits zero) |
| `R12` | Guest `ESP` |
| `R14` | Guest `FS` base (the KPCR pointer) |
| `R15` | Pointer to `Frame` (`frame.rs`: saved registers, control flags, RDTSC anchor) |
| `R8` | Host base of guest address 0 (`0` in zero-base mode) |
| `R9 R10 R11 R13` | Scratch (`R13D` passes target guest `EIP` into the dispatcher) |
| `RSP` | Shadow return-prediction stack (not the Rust host stack) |
| `RFLAGS` | Guest `CF`, `PF`, `AF`, `ZF`, `SF`, `OF`, `DF`, and `ID` |
| x87, MMX, XMM0-7, MXCSR | Guest floating-point and vector state |

Translation details:

- **ESP (`R12`) and high-byte registers:** Because `R12` requires a REX prefix (which forbids
  `AH`/`CH`/`DH`/`BH`), instructions combining `ESP`-based addressing with a high-byte register
  compute the address into an unused low register temporarily saved in `R13`.
- **Legacy 32-bit forms:** One-byte `INC`/`DEC`, opcode group `0x82`, `moffs` moves, and 16-bit
  addressing (`67` prefix) are re-encoded explicitly for 64-bit mode.
- **MMX with `66` prefix:** Decoded without the `66` prefix so it executes as MMX rather than SSE2,
  matching the Xbox's Pentium III.
- **Virtual `IF` and `AC`:** Stored in `Frame` (`vif`, `vac`) because user-mode code cannot toggle
  hardware `IF`. `CLI`/`STI` update `vif`; `PUSHFD`/`POPFD` splice `vif`/`vac` without disturbing
  arithmetic flags. After `STI`/`POPFD`/`IRETD`, if `RunFlags::exit_when_interruptible` is set and
  `IF = 1`, execution exits with `Exit::Kicked`.
- **Stack ops (`PUSH`/`POP`/`ENTER`/`LEAVE`):** Lowered to stores and loads via `R12`, always
  performing memory stores before adjusting `R12` so a faulting stack access leaves `ESP` intact
  for clean retry.
- **FS-relative operands:** Add `R14D` (`fs:[0x28]` becomes `[r14d + 0x28]` or `gs:[r14d + 0x28]`).
  Segment selectors read as the flat Xbox model (`CS=0x08`, `DS/ES/SS=0x10`, `FS=0x28`).
- **String ops (`MOVS`/`STOS`/`CMPS`/`SCAS`/`LODS`):** Offset `RSI`/`RDI` by `R8` before and
  zero-extend back to 32 bits after (or run directly in zero-base mode), keeping the low 32 bits
  exact even if a `REP` faults mid-string.

## x87, MMX, SSE, and deferred `FXSAVE`

x87, MMX, and SSE execute natively on the host processor, except when the host's hardware
`RCPSS`/`RCPPS` or `RSQRTSS`/`RSQRTPS` approximations differ from the Xbox's Pentium III (probed
once at startup), in which case exact Pentium III lookup tables (`p3_approx.rs`) are emitted
inline. To avoid paying `FXSAVE`/`FNINIT`/`FXRSTOR`
on every kernel trap or MMIO exit for the same guest thread, host FPU/SSE state stays live across
re-entries on the same context and `FXSAVE`/`FXRSTOR` runs lazily only when switching to a
different guest thread, syncing for a savestate, or exposing registers to Rust. Redundant
`WRGSBASE` and `LDMXCSR` writes are also skipped when unchanged.

Because the host executes in 64-bit mode, the `FXSAVE` image carries host x87 instruction/data
pointers and `XMM8-15`; cross-backend comparisons mask out bytes `6..24` and `288..416`.

## Blocks, chaining, shadow stack, and inline `RDTSC`

A translated block runs until a control transfer, 256 instructions, a page boundary after 32
instructions, or an instruction handled in Rust. Code lives in a 128 MiB code cache (flushed whole
if full). Blocks translated from unwatched pages embed a lightweight self-check against guest
bytes so self-modifying code on untracked pages retranslates automatically.

- **Direct chaining:** Direct branches start as `jmp` to a lookup stub and are patched directly to
  the target block once translated.
- **Dispatcher:** Probes a 65,536-slot, two-way table indexed by `eip & 0xFFFF` using flag-preserving
  `LEA`/`MOV`/`JRCXZ` sequences. Trap-range addresses never receive blocks and exit with `Exit::Trap`.
- **Shadow return stack:** Guest `CALL` pushes the guest return address on the guest stack and its
  negation onto a private 2 MiB host shadow stack (`RSP`), then executes a host `call`. Guest `RET`
  verifies the return address against the shadow top without touching flags and executes a host
  `ret 8` on match, keeping the CPU's hardware return predictor accurate. Mismatches (`longjmp`,
  thread switch) flush the shadow stack and fall back to the dispatcher. The shadow stack is
  preserved across exits on the same thread when safe.
- **Inline scaled `RDTSC`:** Translated `RDTSC` calls an inline stub (`stubs.rs`) that executes
  hardware `rdtsc` and scales it against the anchored guest clock in `Frame` without spilling XMM
  registers or leaving translated code (falling back to `Bus::tsc` when unanchored).

## Fault-based kick polling

Rather than emitting a conditional branch to poll an atomic flag on every backward branch, blocks
use a **branchless fault-based kick poll**: backward-branch and dispatcher entry points touch a
dedicated host kick page. Calling `Kicker::kick` marks that page inaccessible, causing the next
poll in translated code to trap into the signal handler and return `Exit::Kicked` cleanly at the
block boundary. Straight-line forward chains skip the poll entirely.

## Fault handling, direct MMIO sites, and self-modifying code

A process-wide signal handler (`SIGSEGV`, `SIGBUS`, `SIGFPE`, `SIGILL` with `SA_SIGINFO | SA_ONSTACK`)
intercepts faults whose `RIP` falls inside a translator code cache (chaining any other fault to the
previous handler). The signal handler records fault metadata in `Frame` and redirects `RIP` to the
exit stub so `run` handles the fault in normal Rust context with `&mut dyn Bus`:

1. **MMIO pages and `Sites` caching (`sites.rs`):** On the first fault from a guest instruction
   accessing a device register window, `run` runs the access via `Bus::mmio_read`/`mmio_write` and
   records the instruction's PC in `Sites`. Subsequent translations emit a direct MMIO exit/helper
   for cached sites so repeated polling instructions avoid taking host kernel signals.
2. **Write-tracking and page faults:** `Bus::page_fault(va, pa, write)` runs; `Retry` resumes the
   instruction in place (coalescing sequential write faults in `xb-mem` where possible), while
   `Raise` returns `Exit::Exception` vector 14.
3. **Self-modifying code:** Physical pages containing translated code are write-protected. A guest
   write to a code page drops affected blocks, unprotects the page, and single-steps the store. To
   avoid thrashing when XDK libraries store mutable globals inside `.text` pages, writes landing
   outside every translated block's bytes are counted; after 64 such data-beside-code faults in a
   second, write-protection on that page is relaxed. Writes hitting translated bytes never count.
4. **Other exceptions:** Vectors `0` (divide error), `6` (invalid opcode / `UD2`), `13` (unaligned
   SSE `#GP`), `16` (x87), and `19` (SIMD) return `Exit::Exception` with precise guest `EIP`.

Instructions executed in Rust after leaving translated code: `IN`/`OUT`/`INS`/`OUTS`, `CPUID`
(`xb_cpu::cpuid`), `RDMSR`/`WRMSR`, `INT n`/`INT3`/`INT1`/`INTO`, ring-0 `IRETD`, `MOV` to/from
CRn (`CR0=0x8001003B`, `CR2`=last fault VA, `CR4=0x610`), `SIDT`/`SGDT`/`SMSW`, `BOUND`, nested
`ENTER`, 16-bit `LEAVE`, BCD adjusts, and `SALC`. Unsupported ring-3 `IRETD`, debug registers,
`SYSENTER`, `LIDT`/`LLDT`/`LTR`/`LMSW`, and far transfers return `Exit::Fatal`.

## Limits

- Linux x86-64 only (`host/linux.rs`; Windows x86-64 currently uses `xb-cpu-interp`).
- Requires executable code-cache mappings (RWX or dual-mapped).
- Custom title page-fault handlers (vector 14) are supported via `xb-kernel`; other custom IDT
  vectors and ring-3 code are not.

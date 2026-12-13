# CPU overview and backends

The original Xbox uses a single 733.333 MHz Intel Pentium III (Coppermine-derived x86-32 with x87,
MMX, and SSE, no SSE2). All title code, statically linked XDK libraries (Direct3D, DirectSound,
XAPI), and interrupt service routines execute in ring 0 in a flat 32-bit paged address space.
Because `xboxkrnl.exe` is reimplemented on the host (`xb-kernel`), the CPU's job is to execute
guest code until an export trap, kick, halt, or exception needs the kernel.

## The `xb-cpu` contract

`crates/xb-cpu` (`#![forbid(unsafe_code)]`) defines the backend-neutral interface so `xb-kernel`
and `xb-core` stay agnostic to which execution engine is active:

| Type | Role |
|---|---|
| `Cpu` | Single-threaded execution engine owned by `guest-cpu`; runs a `Context` until an `Exit` |
| `Context` | Complete guest thread state: `Regs` (`EAX`..`EDI`, `EIP`, `EFLAGS`, `fs_base`) plus 512-byte `FxState` (x87/MMX/SSE in `FXSAVE` layout; default x87 CW `0x027F`, MXCSR `0x1F80`) |
| `Bus` | Synchronous callbacks served without returning from `Cpu::run`: `mmio_read`/`mmio_write`, `io_read`/`io_write`, `page_fault`, `tsc`, `rdmsr`/`wrmsr` |
| `Mapper` | Mirrors `xb-mem` guest virtual page-table updates (`map`, `map_mmio`, `unmap`) into the backend |
| `PageProtector` | Thread-safe synchronous per-physical-page access restriction (`ReadWrite`, `Read`, `None`) for GPU write tracking |
| `Kicker` | Thread-safe handle allowing other threads (`IrqHub`, `xb-clock`, `RunControl`) to interrupt `Cpu::run` cleanly at an instruction boundary |
| `RunFlags` | Per-call run flags, notably `exit_when_interruptible` when an interrupt is pending while `IF = 0` |

### Exit reasons (`Exit`)

| Variant | Meaning |
|---|---|
| `Trap` | `EIP` entered the reserved trap range (`Cpu::set_trap_range`, `0x8FF0_0000..0x8FF0_1000`); `EIP` names the kernel export or callout return sentinel |
| `Kicked` | Another thread called `Kicker::kick`, or `IF` became `1` with `exit_when_interruptible` set |
| `Halt` | Guest executed `HLT` (`EIP` points past it) |
| `Exception { vector, error_code, address }` | Unresolved processor exception (divide error `0`, breakpoint `3`, invalid opcode `6`, general protection `13`, page fault `14`, x87/SIMD `16`/`19`) |
| `TlbFlush` | Guest modified CR3 or ran `INVLPG` on a backend tracking title-owned page tables |
| `SoftwareInterrupt(n)` | Guest executed `INT n` (`n != 3`) |
| `Fatal(String)` | Unsupported instruction or host failure |

## Backends and platform selection

Three crates implement `xb_cpu::Cpu`:

| Crate | Mechanism | Platforms | Default selection |
|---|---|---|---|
| [`xb-cpu-x64`](cpu-x64.md) | Direct x86-32 to x86-64 binary translator (`iced-x86`) | Linux x86-64 | Default (`Auto` and `Translator`) on Linux x86-64 |
| [`xb-cpu-interp`](cpu-interp.md) | Portable Rust x86-32 interpreter + AArch64 JIT | All platforms (AArch64 JIT on macOS, Linux, Android arm64) | Default on Linux arm64, macOS arm64, Android arm64, Windows x86-64 |
| [`xb-cpu-kvm`](cpu-kvm.md) | Linux `/dev/kvm` hardware virtualization (1 vCPU) | Linux x86-64 | Developer opt-in (`XBEMU_CPU=kvm` or menu CPU backend = KVM) |

Guest threads are switched purely in software by passing another thread's `Context` to `Cpu::run`.
Interrupts are never delivered through a hardware PIC: `IrqHub` kicks the CPU, and when `IF = 1`,
`xb-kernel` builds the ISR call frame on the guest stack directly ([Kernel runtime](kernel.md)).

## Cross-backend verification

The three backends serve as differential oracles for each other. `xb-cpu-kvm`, `xb-cpu-x64`, and
`xb-cpu-interp` share instruction and control-flow test suites (`testing` modules) that run the
same guest code and initial `Context` on each available backend (including interpreted and
AArch64-JIT modes in `xb-cpu-interp`) and assert identical final registers, flags, x87/MMX/SSE
state, and guest RAM.

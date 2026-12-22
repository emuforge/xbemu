# Interpreter and AArch64 JIT (`xb-cpu-interp`)

`InterpCpu` implements `xb_cpu::Cpu` in portable Rust with a software page table, plus an AArch64
code generator for hot blocks. It makes no assumption about host architecture or host page size
(running cleanly on 4 KiB and 16 KiB Apple silicon pages alike) and requires no OS virtualization
support. It is the default CPU backend on Linux arm64, macOS arm64, Android arm64, and Windows
x86-64.

Source map (`crates/xb-cpu-interp/src/`): `cpu.rs` (run loop, `Cpu` implementation), `mem.rs`
(software page table and `PageProtector`), `cache.rs` (decoded block cache and code-line
invalidation), `fast.rs` (specialized decoded instruction handlers), `exec.rs` (integer and system
instructions), `flags.rs` (lazy arithmetic flag evaluation), `x87.rs` / `f80.rs` (x87 FPU),
`simd.rs` (MMX and Pentium III SSE), and `jit/` (`a64.rs`, `native.rs`, `mod.rs`).

## Software address space and write tracking

Unlike `xb-cpu-x64` and `xb-cpu-kvm`, `InterpCpu` never relies on host `mprotect` or OS signals
for guest memory protection:

- `mem.rs` maintains a flat 4 GiB software page table (one entry per 4 KiB guest page) plus a
  per-physical-page access mask updated by `PageProtector::protect`.
- Guest loads and stores translate through the software table into `xb_mem::Ram`'s bounds-checked
  byte copies, remaining 100% safe Rust outside `src/jit/`.
- **`PageProtector::protect` is synchronous:** when another thread (such as `xb-gpu`) restricts a
  physical page, `protect` blocks until `guest-cpu` acknowledges the updated mask. The CPU checks
  for pending protection updates before every block (blocks are capped at 64 instructions) and
  between elements of string instructions, never while inside a `Bus` callback.

## Restartable instructions and decoded block cache

Every instruction handler is strictly restartable: it reads all source operands before writing any
destination, and commits memory stores before updating registers. If a memory access triggers a
page fault or MMIO exit, `cpu.rs` restores the instruction's integer registers and flags before
returning or retrying. String instructions (`REP MOVS`/`STOS`/etc.) commit element by element.

- **Decode once (`cache.rs`, `fast.rs`):** Each guest block (up to 64 instructions) is decoded
  once with `iced-x86` and lowered into compact specialized handlers chosen for the exact operand
  form.
- **Lazy flags (`flags.rs`):** Arithmetic flags (`CF`, `PF`, `AF`, `ZF`, `SF`, `OF`) are computed
  on demand when an instruction actually reads flags, avoiding flag work on back-to-back ALU ops.
- **Fine-grained self-modifying code tracking:** Decoded instruction bytes are tracked per 64-byte
  line of each physical page. A guest store to a line holding decoded code invalidates blocks on
  that page before the next block runs, while stores to unrelated data lines on the same page
  invalidate nothing. Host code writes arrive via `Cpu::invalidate_code`.

## x87, MMX, and Pentium III SSE

- **x87 (`x87.rs`, `f80.rs`):** Arithmetic uses `f64` (rounded to single precision when a thread's
  x87 control word selects 24-bit precision). Exact 80-bit bit patterns are preserved verbatim for
  values loaded and stored without arithmetic (`FLD m80`, `FILD m64`, MMX aliasing). Registers use
  a plain `#[repr(C)]` layout (`f80::Fpr`) so AArch64 JIT code can access MMX registers in place.
- **Deterministic NaN selection:** When an x87 operation receives two NaNs, the result follows the
  Intel SDM Vol. 1 Table 4-7 rule explicitly rather than depending on host FPU operand order.
- **MMX and SSE (`simd.rs`):** Packed integer instructions with a `66` prefix execute as MMX,
  matching the console's Pentium III (which has no SSE2).

## AArch64 JIT (`src/jit/`)

On AArch64 hosts (macOS, Linux, and Android), blocks that execute repeatedly are compiled into
native AArch64 machine code:

- **Coverage:** Compiles common integer ALU/control-flow forms, string move/store loops, NEON
  implementations of MMX and the most frequent SSE forms, and double-precision hardware
  instructions for common x87 forms. Unhandled forms fall back seamlessly to the interpreter's
  handlers.
- **Dispatcher and chaining:** Compiled blocks transition directly via patched single-instruction
  branches (`B rel26`) for direct exits (unpatched automatically on self-modifying code,
  page-table remaps, or trap-range changes) and fall back to a 256 KiB L2-resident indirect lookup
  table for computed targets. Hot flag checks (`JE`/`JNE`, `SETcc`, and `ADD`/`INC`/`DEC` host
  condition codes) execute inline. Execution returns to the Rust run loop whenever a kick is
  pending, `EIP` enters the trap range, a write-tracking protection update needs acknowledgment, a
  guest store hits a decoded code line, or the target block is uncompiled.
- **Executable memory:** Uses forge's shared `forge-jit-memory` crate: dual-mapped RW/RX memory on
  Linux and Android, `MAP_JIT` with cache invalidation on macOS. Hardened-runtime signed macOS
  builds require the `com.apple.security.cs.allow-jit` entitlement; without it, `InterpCpu` falls
  back automatically to pure interpretation.
- **`unsafe` boundary:** The crate root has `#![deny(unsafe_code)]`; `unsafe` is confined to
  `src/jit/native.rs` (entering generated code and raw-pointer callbacks) and executable memory
  setup.

## Verification and limitations

- `cargo test -p xb-cpu-interp` runs the shared `xb-cpu-kvm` and `xb-cpu-x64` test snippets in
  both interpreted and forced-compiled modes, compares every compiled form against the interpreter
  from random register states, and checks AArch64 instruction encodings against expected machine
  words.
- **Performance:** Even with AArch64 JIT compilation, `InterpCpu` is slower than `xb-cpu-x64` on
  heavy CPU-bound scenes; Windows x86-64 currently runs interpreted (no x86-64 JIT in
  `xb-cpu-interp`).
- **Title-owned tables:** Custom page-fault handlers (vector 14) work when configured by
  `xb-kernel`, but custom handlers for other vectors and ring-3 execution are not supported.

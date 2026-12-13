# How it was made

xbemu is a pure-Rust original Xbox emulator core built by an owner working with AI agents, ported
from [xbased](https://github.com/crazyriddler/xbased) (which derives from
[hakuX](https://github.com/rfandango/hakuX) and [xemu](https://github.com/xemu-project/xemu)).
Because xbemu replaces the Xbox's kernel (`xboxkrnl.exe`) on the host so titles boot without a BIOS
or dashboard, this page documents what the owner decided, how the emulator was built in order, how
subsystems were verified, and what that verification can and cannot show. See
[Attribution](../ATTRIBUTION.md) and the harness's
[firmware policy](https://github.com/emuforge/harness/blob/main/guides/firmware.md).

## What the person decided, and what agents did

| Decided by the owner | Done by agents |
|---|---|
| **2026-11-26:** Port xbased's HLE-kernel design into a layered Rust workspace under GPL-3.0-or-later; games and homebrew only (no BIOS, no dashboard, no full-system emulation) | Built the layered crate architecture (`xb-types`, `xb-formats`, `xb-mem`, `xb-fs`, `xb-cpu`, `xb-cpu-kvm`, `xb-cpu-x64`, `xb-kernel`, `xb-devices`, `xb-gpu`, `xb-apu`, `xb-core`) with strict `unsafe` boundaries and unit tests |
| **2026-11-26:** Start with vendored C/C++ GPU and APU implementations behind Rust traits (`GpuHost`, `ApuHost`) so real titles could boot immediately while planning a full Rust rewrite | Wired the NV2A register front end (`xb-gpu`) and MCPX APU interface (`xb-apu`) over the reference implementations, then verified real titles booting end-to-end |
| **2026-11-26:** Target portability beyond Linux x86-64 (macOS Apple silicon, arm64 Linux, Windows, Android) | Built `xb-cpu-interp` (portable x86-32 interpreter + AArch64 JIT with NEON MMX/SSE and x87 codegen), cross-platform `xb-mem` shared memory, and MoltenVK packaging |
| **2026-11-28:** Drive compatibility by running collections headlessly and fixing root causes rather than per-title hacks | Built `apps/xbemu-lab`, ran unattended sweeps, clustered failure causes (`XLaunchNewImage` restarts, thread/scheduler edge cases, page-table handling, I/O namespace rules), and fixed them in `xb-kernel`, `xb-fs`, and `xb-gpu` |
| **2026-12-02:** Unify standalone apps across emuforge on shared `forge-app`, `forge-state`, and `forge` release pipelines | Migrated `apps/xbemu` onto `forge-app` (with legacy settings/slot migration), `forge-state` versioned savestates, `forge-extra-aa` (FXAA), `apps/xbemu-core` (`forge-c`), and shared CI/release workflows |
| **2026-12-06:** Enforce the firmware boundary rule: the Xbox's encrypted firmware is never dumped, watched, disassembled, or copied | Kept `xb-kernel` strictly on public documentation (nxdk `xboxkrnl.exe.def`, CC0) and reference behavior from xbased |
| **2026-12-13:** Replace the remaining vendored C/C++ GPU renderer and MCPX APU with pure Rust | Ported the entire NV2A push-buffer/Kelvin decoder, GLSL 4.50 generator, pure-Rust GLSL-to-SPIR-V compiler, `ash` Vulkan renderer, 256-voice VP, and Motorola DSP56300 core + x86-64 JIT to Rust, deleting all vendored C/C++ sources |
| **2026-12-13:** Optimize hot paths across CPU, kernel, memory, GPU, and APU without changing guest-visible behavior | Implemented inductive wait-loop proving, zero-base guest memory, fault-based kick polling, inline scaled RDTSC, deferred FXSAVE, coalesced write faults, command-ring pipeline lookahead, uber-GPL prewarming, and AVX2/FMA VP and YUV kernels |

## How it was built, in order

1. **Workspace foundation and formats (`xb-types`, `xb-formats`, `xb-mem`, `xb-fs`):** Defined the
   layer boundaries, parsed CCI/XISO/XDVDFS/XBE images, built physical RAM and software page-table
   management with synchronous write tracking, and mapped the Xbox I/O object namespace onto host
   directories and disc trees.
2. **CPU abstraction and Linux x86-64 backends (`xb-cpu`, `xb-cpu-kvm`, `xb-cpu-x64`):** Built the
   backend-neutral `Cpu` / `Bus` / `Mapper` / `PageProtector` contract with KVM as a native
   execution oracle and the x86-64 binary translator as the default host backend, cross-checked
   against each other on identical guest snippets.
3. **HLE kernel and register devices (`xb-kernel`, `xb-devices`):** Implemented `xboxkrnl.exe`
   export dispatch over a reserved trap range, thread scheduling, IRQL/DPC/APC/ISR callouts, SEH,
   virtual/contiguous/pool memory, XBE loading and warm restarts (`XLaunchNewImage`), plus USB
   OHCI/hub/XID gamepads, ACPI/GPIO ports, AC'97, and the nvnet link-down stub.
4. **Portable CPU and multi-platform bring-up (`xb-cpu-interp`, `apps/xbemu`, `apps/xbemu-core`):**
   Added the portable Rust x86-32 interpreter and AArch64 JIT, moved the standalone app onto
   `forge-app`, added the `forge-c` shared library (`xbemu-core`), and brought up CI release builds
   for Linux (x86-64 and arm64, glibc and musl), Windows x86-64, macOS arm64, and Android arm64.
5. **Compatibility lab and systematic root-cause fixing (`apps/xbemu-lab`):** Used headless sweeps
   and structured `--log debug` comparisons against xbased to resolve high-impact classes of
   failures: in-process `XLaunchNewImage` restarts with persisted RAM, title-owned page tables,
   kernel pool relocation out of contiguous-memory paths, long-filename truncation rules, and
   render-target writeback coherency.
6. **Pure-Rust GPU and APU rewrite (`xb-gpu`, `xb-apu`):** Replaced all vendored C/C++ code with
   pure Rust implementations covering NV2A push-buffer decoding, fixed-function/VSH/PSH shader
   generation, a zero-dependency GLSL 4.50 to SPIR-V compiler, an `ash` Vulkan 1.1+ backend with
   GPL and async pipeline caching, the 256-voice MCPX VP, and the Motorola DSP56300 emulator and
   x86-64 JIT.
7. **Hot-path optimization pass:** Profiled and optimized the pure-Rust stack across `xb-kernel`,
   `xb-cpu-x64`, `xb-mem`, `xb-gpu`, and `xb-apu` while preserving differential test agreement and
   savestate layout invariants ([Performance](performance.md)).

## Verification methods

- **Cross-backend CPU oracle:** Guest-code test suites run identically across `xb-cpu-kvm` (native
  x86 hardware execution), `xb-cpu-x64`, and `xb-cpu-interp` (both interpreted and AArch64
  JIT-compiled), asserting identical registers, flags, and memory.
- **DSP56300 differential self-test:** `xb-apu` tests compare the x86-64 DSP56300 JIT recompiler
  against the pure-Rust DSP56300 interpreter across instruction, addressing, loop, and DMA cases.
- **Headless Vulkan and presentation tests:** `xb-gpu` unit tests cover register timing, swizzling,
  VSH CPU evaluation, GLSL generation, SPIR-V compilation, and write barriers; integration tests
  exercise Vulkan device lifecycle, render scaling, FXAA, gamma ramps, and cross-device FD sharing.
- **Savestate layout regression tests:** `the_saved_layout_of_...` tests across `xb-core`,
  `xb-kernel`, `xb-devices`, `xb-gpu`, and `xb-apu` lock down every serialized section's shape so
  unversioned layout drift fails CI immediately.
- **Local title tests and `xbemu-lab`:** Developers run real title boot, reload, and draw tests
  against their own images linked in `titles/`, and run unattended sweeps through `xbemu-lab` whose
  results are published in the
  [compatibility database](https://emuforge.org/emulators/xbemu/compatibility/).

## What this can and cannot show

- **Not a clean-room implementation:** xbemu is a GPL-3.0-or-later derived work of xbased, hakuX,
  and xemu (and QEMU/Hatari via xemu), written with AI agents. Every source project is credited in
  [Attribution](../ATTRIBUTION.md).
- **No console firmware inspection:** The original Xbox's encrypted MCPX boot ROM and kernel binary
  are never dumped, watched, disassembled, or bundled. HLE behavior rests on public documentation
  (such as nxdk's CC0 headers) and the reference emulators.
- **CI does not test real games or Vulkan GPUs:** Unit, clippy, formatting, license, and docs
  checks run on every push in CI, while KVM, Vulkan, and real-title tests run locally on developer
  machines.
- **Automated runs do not prove full playability:** Passing unit tests, headless sweeps, or short
  boot/render tests shows that subsystems initialize and produce frames, not that a game plays
  without glitches to its ending. Actual per-game observations belong only in the compatibility
  database.

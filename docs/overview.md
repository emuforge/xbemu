# Original Xbox games, straight from the disc image

xbemu plays games and homebrew for the original Xbox. **There is no BIOS to supply and no dashboard
to boot:** the console's kernel (`xboxkrnl.exe`) is reimplemented on the host in Rust, and a title
starts directly from its disc image (CCI, XISO, or a raw image). **Your own game is the only file
it needs.**

It is early. Builds are published for Linux (x86-64 and arm64, glibc and musl), Windows (x86-64),
macOS (Apple silicon, via MoltenVK), iOS (arm64, via MoltenVK), and Android (arm64), both as
standalone apps and as dynamic `forge-c` core libraries. [Status](status.md) says what is
implemented and where the known gaps are.

## Where it comes from

xbemu's Rust codebase was ported from [xbased](https://github.com/crazyriddler/xbased), which grew
out of [hakuX](https://github.com/rfandango/hakuX) and [xemu](https://github.com/xemu-project/xemu)
(along with QEMU and Hatari's DSP56300 core). The kernel architecture, device models, NV2A
push-buffer renderer, and MCPX audio processor follow their design and research, and xbemu rests on
the work of those authors.

Every crate in the workspace, including the NV2A Vulkan renderer (`xb-gpu`) and the MCPX audio
processor and DSP56300 recompiler (`xb-apu`), is now pure Rust with no vendored C or C++ code.
[Attribution](../ATTRIBUTION.md) lists the full lineage and licenses.

## What we added

- **Pure-Rust NV2A GPU and MCPX APU.** The NV2A push-buffer decoder, GLSL-to-SPIR-V compiler,
  `ash`-based Vulkan renderer ([NV2A shaders](hw/nv2a-shaders.md),
  [NV2A Vulkan](hw/nv2a-vulkan.md)), voice processor, and Motorola DSP56300 interpreter and x86-64
  / AArch64 GP JIT ([MCPX APU](hw/mcpx-apu.md)) are written in Rust, removing the vendored C/C++
  build dependencies.
- **Portable CPU backends and host optimizations.** An x86-64 translator with zero-base guest
  memory and fault-based kick polling on Linux x86-64 ([x86-64 translator](hw/cpu-x64.md)), a
  portable Rust interpreter with an AArch64 JIT for Apple silicon, Linux arm64, Android, and
  Windows ([Interpreter and AArch64 JIT](hw/cpu-interp.md)), an opt-in KVM oracle backend
  ([KVM backend](hw/cpu-kvm.md)), and inductive wait-loop proving in the kernel
  ([Performance](performance.md)).
- **In-process warm restarts (`XLaunchNewImage`).** Titles that chain into another executable on
  disc restart in the same process while preserving launch data and persisted memory
  ([Kernel runtime](hw/kernel.md)).
- **Systematic compatibility-lab testing.** Agents run collections headlessly through `xbemu-lab`,
  group failures by root cause, and fix underlying kernel, storage, CPU, and GPU defects rather
  than adding per-title hacks ([How it was made](how-it-was-made.md)). Live per-game results are
  published in the [compatibility database](https://emuforge.org/emulators/xbemu/compatibility/).
- **Shared emuforge app, core library, and ecosystem.** A standalone app on `forge-app` with the
  shared mini-frontend pause menu (16 languages with OS locale detection, DPI-aware landscape and
  portrait layouts, ten savestate slot cards with thumbnails and cache-partition deduplication in
  [Savestates](savestates.md), and mouse/keyboard/gamepad/touch navigation), render scaling up to
  4x, optional FXAA, up to four gamepads with analog buttons and rumble, plus a dynamic `forge-c`
  core (`xbemu-core`) for the [emuforge frontend](https://emuforge.org/frontend/) and
  [emuserver](https://emuforge.org/server/) (browser streaming via Linux 3-slot DMA-BUF zero-copy
  encoding, on-demand disc streaming for paired apps, and cross-device save and savestate sync; see
  [Using xbemu](using.md)).

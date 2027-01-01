# Status

What is implemented today and what is not. [Roadmap](../ROADMAP.md) describes upcoming work. What
individual games do belongs in the
[compatibility database](https://emuforge.org/emulators/xbemu/compatibility/), never here.

## The console

| Subsystem | Crate | State |
|---|---|---|
| Disc and executable formats | `crates/xb-formats` | Implemented: CCI (single and split sets), XISO, raw XGD1/2/3 images, XDVDFS, and XBE parsing/decryption |
| Guest RAM and write tracking | `crates/xb-mem` | Implemented: 64/128 MiB shared physical RAM, 4 GiB software page table, relocation allocator, and synchronous per-page `WriteTracker` with coalesced write faults and batched dirty marking |
| CPU: x86-64 translator | `crates/xb-cpu-x64` | Implemented: default backend on Linux x86-64; zero-base guest memory, fault-based kick polling, inline scaled RDTSC, deferred FXSAVE, direct MMIO site patching |
| CPU: interpreter and AArch64 JIT | `crates/xb-cpu-interp` | Implemented: default backend on Linux arm64, macOS arm64, iOS arm64, Android arm64, and Windows x86-64; AArch64 JIT compiles hot blocks (with direct block chaining, inline hot flag paths, NEON MMX/SSE, and common x87 forms); slower than the x86-64 translator on heavy scenes |
| CPU: KVM backend | `crates/xb-cpu-kvm` | Implemented: Linux x86-64 developer option (`XBEMU_CPU=kvm`) and cross-check oracle; savestates are not interchangeable with the translator |
| HLE kernel (`xboxkrnl.exe`) | `crates/xb-kernel` | Implemented: 219 function exports (20 with guest-code fast paths), 34 data exports, 36 stand-ins (`STUBS.md`), 82 unimplemented (stop with a diagnostic); scheduler, SEH, virtual/contiguous/pool memory, EEPROM, crypto, `XLaunchNewImage` warm restarts, inductive wait-loop prover |
| Storage and I/O namespace | `crates/xb-fs` | Implemented: `\Device\CdRom0`, `\Device\Harddisk0\Partition0..9`, per-title cache partitions (`Partition3..5`), case-preserving host path mapping, async I/O workers |
| NV2A GPU (pure Rust) | `crates/xb-gpu` | Implemented: register front end, vblank/PTIMER timing, push-buffer/Kelvin decoder, fixed-function/VSH/PSH GLSL 4.50 generators, pure-Rust GLSL-to-SPIR-V compiler, `ash` Vulkan 1.1+ renderer (1x to 4x scale, optional FXAA, forced anisotropy, GPL/async pipeline caching, UMA/external-memory import on supported GPUs, cross-API FD, Android `AHardwareBuffer` and macOS `IOSurface` frame sharing) |
| MCPX APU (pure Rust) | `crates/xb-apu` | Implemented: device registers, 256-voice VP (ADPCM-XQ, 8-point Lagrange resampling, SVF/ParaEQ/I3DL2/HRTF, AVX2/FMA and AArch64 NEON kernels), Motorola DSP56300 GP/EP cores with x86-64 and AArch64 JIT recompilers (GP), scatter-gather DMA, 48 kHz stereo and 5.1 output |
| USB, XID, and small devices | `crates/xb-devices` | Implemented: OpenHCI 1.0 controller, 4-port root hub, XID gamepad with analog buttons and dual rumble, ACPI/GPIO ports, AC'97 codec interface, nvnet NIC stub (link down) |
| Machine and savestates | `crates/xb-core` | Implemented: unified `Core` API, multi-title same-process reload, `XLaunchNewImage` restarts, LZ4-compressed versioned `forge-state` savestates with cache-partition deduplication |

## The apps

| App | Crate | State |
|---|---|---|
| Standalone app | `apps/xbemu` | Implemented on `forge-app`: Linux (x86-64/arm64, glibc/musl), Windows (x86-64), macOS (arm64 `.app` with bundled MoltenVK), iOS (arm64 `.ipa` with bundled MoltenVK), Android (arm64 APK); shared 16-language mini-frontend pause menu, 4 gamepads, 10 savestate slots with thumbnails, `--control`, `--core`, default-built `aa` (FXAA) extra |
| Dynamic `forge-c` core | `apps/xbemu-core` | Implemented on `forge-c`: `cdylib` (`emuforge.h`, ABI 0.5 including 3-slot DMA-BUF ring) packaged for all release platforms (`*-core.zip`) |
| Compatibility lab | `apps/xbemu-lab` | Implemented: headless unattended sweeps with telemetry and crash recovery, `identify`, `list`, human `play`/`played`, live Unix sessions, profiling, `tools/bucket_sweep.py` clustering, and compatibility result packing |
| Libretro and WebAssembly | none | Not offered (browser play is via `emuserver` streaming): see [Why xbemu is not a libretro or WebAssembly core yet](#why-xbemu-is-not-a-libretro-or-webassembly-core-yet) |

## Commandments not kept yet

Against [emuforge's ten commandments](https://github.com/emuforge/harness/blob/main/guides/commandments.md):

| | Missing |
|---|---|
| 1. The interface | `xb-core` exposes its own Rust interface; `apps/xbemu-core` bridges it to `forge-c` while live-core interface details mature |
| 2. One binary | Standalone binaries and `apps/xbemu-core` dynamic libraries are packaged separately by forge's release scripts |
| 3. Steps aside | `--core` hides the menu and hands settings to the front end, but keeps its own window and audio output; libretro is not supported yet |
| 5. The base and settings | Settings are declared as data in `apps/xbemu/src/lib.rs` rather than queried from `xb-core`; several console settings (`widescreen`, `av_pack`, `region`, `pal60`, `audio_dsp`, `cache_shaders`, `cpu`) apply on reset |
| 6. Loading again | Switching between 64 MiB (retail) and 128 MiB (debug kit) RAM sizes or changing GPU devices requires a new process because the renderer binds RAM size and Vulkan device once per process |
| 7. Never the game | Fast disc loading keeps console timing for a small number of titles sensitive to instant reads, and widescreen overrides exist for titles whose 16:9 mode clips UI |
| 8. A standard build and speed | No automated speed benchmark gate in CI yet; `dsp-recompiler` is a Cargo feature and diagnostic environment variables (`XBEMU_WAIT_LOOPS`, `XBEMU_WAIT_CLOCK`, `XBEMU_FRAME_HOLD`, `XBEMU_GPU_RAM_COPY`) can alter runtime behavior |
| 9. Tested in every mode | CI has no game discs and no Vulkan GPU, so `--core`, `--control`, Vulkan headless tests, and title tests run locally rather than in CI |

## Known gaps and guesses

- **Platform coverage:** Intel macOS (`x86_64`) is not built; Windows x86-64 uses the portable
  interpreter rather than `xb-cpu-x64` (which is Linux-only today).
- **MoltenVK limitations (macOS):** MoltenVK lacks point-mode polygons, sampler LOD bias, and wide
  lines, which affects a small subset of NV2A draw states.
- **Title-owned page tables and custom IDTs:** Savestates are refused for titles that modify their
  own page directory or IDT because those processor tables are not serialized yet. On the
  translator and interpreter, the self-mapped page table view at `0xC000_0000` serves live PTEs
  and PDEs, and a title's custom page-fault handler (vector 14) runs, but custom handlers for
  other vectors do not.
- **Ring-3 guest code:** Titles that attempt to execute ring-3 code are stopped on the translator
  and interpreter; under KVM, thread privilege rings are not preserved across thread switches.
- **Unimplemented hardware:** Networking (nvnet always reports link down), memory units, Xbox
  Communicator headset, CHD and extracted-folder disc loading, and GPU selection in the menu
  (currently controlled via `XBASED_GPU`).
- **Guest RAM zero-copy import:** `VK_EXT_external_memory_host` direct RAM import is enabled on
  x86-64 integrated GPUs that support it (such as Intel iGPUs); discrete GPUs and Android /
  AArch64 hosts stage through host-visible coherent buffers.
- **Savestate compatibility across backends and layouts:** KVM savestates do not load on the
  translator or interpreter (and vice versa). Savestates from incompatible `STATE_LAYOUT` versions
  are rejected cleanly with an error.
- **Memory inspection tools:** `read_memory` and `write_memory` on `--control` / `--core` are not
  wired yet because guest RAM is mutated concurrently by console threads.
- **macOS gamepad input:** Some USB controllers require Apple's GameController framework beyond
  what `gilrs` reads alone, and Core Haptics rumble is not yet wired into `forge-app` on macOS.
- **Audio and display servers:** Non-48 kHz stereo output devices are lightly tested; on Linux,
  Wayland is tested more heavily than X11.

### Why xbemu is not a libretro or WebAssembly core yet

- **Libretro:** Libretro expects a stepped core (`retro_run` advances one frame and returns pixels
  or draws into a front-end-owned graphics context). While `forge-libretro` supports `Pace::Own`
  live cores, xbemu runs asynchronously on its own guest CPU, GPU vblank/decode/render, and APU
  threads and `xb-gpu` creates its own Vulkan instance and device; exposing a libretro target still
  requires front-end Vulkan device sharing or presentation integration.
- **WebAssembly:** xbemu depends on multi-threaded native execution, native CPU translation/JIT
  backends, and Vulkan 1.1+ rendering, which do not map to `wasm32-unknown-unknown`. Browser
  playback is instead delivered by [emuserver](https://emuforge.org/server/) streaming frames from a
  native Linux host via zero-copy DMA-BUF encoding.

# Features

xbemu implements the
[base](https://github.com/emuforge/harness/blob/main/guides/commandments.md#the-base) shared by
emuforge emulators alongside original Xbox hardware emulation. **State** is *done*, *started*,
*planned*, or *not for this console* with the reason.

## The base

| Feature | State |
|---|---|
| Standalone app, `--control`, `--core`, and dynamic `forge-c` core (`emuforge.h`) | started: standalone, `--control`, `--core`, and `apps/xbemu-core` (`forge-c`) are done; libretro is not yet offered ([Status](status.md#why-xbemu-is-not-a-libretro-or-webassembly-core-yet)) |
| Boot directly from disc image without BIOS or dashboard | done: `.cci` (single and split), `.xiso`, and raw `.iso` |
| Shared `forge-app` menu overlay: pause, savestates, controls, settings, reset, quit | done (shared 16-language mini-frontend pause menu with OS locale detection, DPI-aware landscape/portrait layouts, thumbnail cards, and mouse/keyboard/gamepad/touch navigation) |
| Window, fullscreen, aspect ratio, VSync, FPS display, screenshots | done |
| Audio output and volume control | done: 48 kHz stereo (5.1 supported in `xb-apu`) |
| Up to four gamepads (hot-plugged), analog buttons/triggers, dual-motor rumble, keyboard port 1 | done |
| Standard emuforge button mapping, customizable in menu | done |
| Console saves (hard disk `Partition1/UDATA` and `TDATA`) | done |
| Ten savestate slots with thumbnails, cache-partition deduplication, `--state` boot | done |
| Settings persisted between runs and applied live where hardware allows | done ([Using xbemu](using.md#settings)) |
| 3D picture options (render scale 1x to 4x, forced anisotropy, widescreen) | done |
| Disc speed toggle (Console / Fast) | done |
| Host performance-profile hold on Linux | done |
| Rewind and fast forward | not for this console: the Xbox runs asynchronously on its own threads rather than deterministic frame steps |
| WebAssembly build | not for this console: requires native threads, native CPU backends, and Vulkan 1.1+ (browser play uses `emuserver` streaming) |
| Streaming from a server | done: the GPU exports a 3-slot 1-frame-late Linux DMA-BUF ring (`forge-c` 0.5 `accepts_dmabuf_ring`, `dmabuf_push`, `dmabuf_wait`, with ABI 0.4 `show_dmabuf` fallback) so `emuserver` encodes frames without CPU readback |

## The console's hardware

| Hardware | State |
|---|---|
| Pentium III x86-32 execution (x87, MMX, SSE) | done: x86-64 translator (Linux x86-64), portable interpreter + AArch64 JIT (arm64/Windows), KVM developer backend |
| Unified 64 MiB (retail) and 128 MiB (debug kit) RAM, virtual memory, write tracking | done |
| HLE Xbox kernel (`xboxkrnl.exe`): threads, waits, IRQL, DPC/APC, SEH, memory, I/O, crypto, EEPROM | started: 219 function exports + 34 data exports implemented, 36 stand-ins, 82 unimplemented ([Kernel exports](hw/kernel-exports.md)) |
| In-process title chaining (`XLaunchNewImage`) with launch data and persisted memory | done |
| NV2A GPU: register front end, vblank/PTIMER timing, gamma ramp, video overlay | done |
| NV2A Kelvin 3D: push-buffer decoder, fixed-function, programmable VSH (`xvs`), texture shaders and register combiners (`psh`) | done (pure Rust) |
| NV2A Vulkan 1.1+ renderer: render scaling (1x to 4x), write-tracking barriers, ZRead/ZWrite, GPL/async shader pipeline cache | done (pure Rust) |
| MCPX APU: 256-voice VP (ADPCM-XQ, 8-point Lagrange, SVF/ParaEQ/I3DL2, 3D HRTF) | done (pure Rust) |
| MCPX DSP56300 Global Processor and Encode Processor + scatter-gather DMA + x86-64 and AArch64 JIT (GP) | done (pure Rust) |
| DVD drive (XDVDFS) and hard disk partitions (`Partition0..9`, per-title cache `Partition3..5`) | done |
| USB OpenHCI 1.0 controller, 4-port root hub, XID gamepad | done |
| ACPI timer port (`0x8008`), MCPX GPIO field port (`0x80C0`), AC'97 codec interface | done |
| Ethernet controller (nvnet) | started: register/PHY stub reporting link down |
| Memory units (MU), Xbox Communicator headset, Xbox Live networking | planned |
| CHD and extracted-folder disc images | planned |

## Extras

[Extras](https://github.com/emuforge/harness/blob/main/guides/commandments.md#extras) are optional
crates outside the core that plug into the app.

| Extra | State |
|---|---|
| Anti-aliasing (`forge-extra-aa`, FXAA 3.11 post-process pass) | done: built by default in `apps/xbemu` and `apps/xbemu-core` behind the `aa` Cargo feature |
| HD texture packs, custom shaders, cheats, uncapped frame rates | planned: core plug points not added yet |

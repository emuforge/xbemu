# Releases

Versioned release notes for xbemu. Live per-game compatibility results are tracked in the
[compatibility database](https://emuforge.org/emulators/xbemu/compatibility/), never here.

## 0.1.9

Bugfix release fixing memory, Vulkan device, and thread retention on game exit in multi-system
front ends and standalone builds.

### Notable changes

- **Clean per-boot GPU and RAM teardown (`xb-core`):** Replaced `Box::leak` in `process.rs` with
  per-boot `Arc<Process>` ownership. `Core::shutdown()` now saves shader caches, breaks internal
  `Arc` cycles (`WriteTracker` events and `IrqHub` kick), calls `Gpu::shutdown()` to join all
  NV2A/Vulkan worker threads and destroy the Vulkan device, and frees the 64/128 MiB guest RAM
  mapping and 64 MiB command ring arena immediately instead of retaining ~450-550 MB and 10 threads
  for the rest of the host process lifetime. Also allows sequential boots across different RAM
  sizes (64 MiB retail and 128 MiB debug kit) in the same process.
- **Shared `forge` `068ffbc` resource cleanup (`forge-app`):** Reuses a single long-lived `gilrs`
  gamepad subsystem instead of creating a duplicate instance on pause-menu open or per session,
  releases imported GPU interop / DMA-BUF / `AHardwareBuffer` / Metal buffers before core drop,
  and trims glibc malloc arenas on Linux when a game ends.

### Documentation and attribution

- [Using xbemu](using.md) | [Status](status.md) | [Features](features.md) |
  [Performance](performance.md) | [Architecture](architecture.md) | [Savestates](savestates.md) |
  [Releasing](releasing.md)
- Credits and GPL-3.0-or-later lineage: [Attribution](../ATTRIBUTION.md)
- Live per-game test results: [compatibility database](https://emuforge.org/emulators/xbemu/compatibility/)

## 0.1.8

Broad emulation accuracy, stability, and performance update across NV2A GPU, x86 CPU, MCPX audio,
Xbox kernel, USB/OHCI, and disc image handling.

### Notable changes

- **NV2A GPU accuracy and stability (`xb-gpu`):** Added per-driver shader/pipeline crash tracking
  and uber-shader fallback, generation-safe GPL teardown, hot-edge-preserving coherence landings,
  PA-based flip queueing, improved depth and W-buffer precision, 2D sampling and convolution
  filters, Vulkan logic-op support, and surface/blit coherence fixes. Fixed live render-scale
  switching and savestate reloads so `RenderWorker::flush_idle` drains the full queue and
  `DeviceCreate` clears stale textures and bindless descriptors cleanly.
- **NV2A GPU and memory performance (`xb-gpu`, `xb-mem`):** Added mixed-primitive indexed strip
  joining with gated 16-word chunked pushbuffer lookahead, sparse vertex gathering, lazy fog
  carry, gradual token-bucket texture reaping, asynchronous on-disk pipeline cache writes, a
  lock-free `WriteTracker::any_dirty` range bitmap fast path in `obj_cpu_rows`, and warm-cache
  gating for `PipeMode::Hybrid` / `PipeMode::Async` probes so cold boots and pending async
  compilations skip redundant synchronous GLSL generation.
- **CPU accuracy and translation (`xb-cpu-x64`, `xb-cpu-interp`):** Added register-operand MMIO
  direct site patching, unwatched self-modifying code self-checks, Pentium III `RCP`/`RSQRT`
  approximation tables on hosts whose native instructions differ, and 8087 NOP encodings.
- **Kernel, memory, filesystem, and disc formats (`xb-kernel`, `xb-mem`, `xb-fs`, `xb-core`,
  `xb-formats`):** Fixed IRQL, APC, and wait-object ordering, LIFO kernel handle reuse, RAM
  reclamation, live self-mapped page-table reads at `0xC000_0000`, filesystem/video compatibility
  edge cases, and added a bounded LRU cache for XDVDFS directory tables.
- **Audio and USB (`xb-apu`, `xb-devices`):** Fixed 3D voice classification, 24-bit sample offset
  wrapping, EBO bounds, stereo downmix fold, and output latency; added OHCI WDH backpressure,
  re-serve on interrupt clear, and a 600 ms boot enumeration hold.
- **Compatibility lab (`xbemu-lab`, `tools/bucket_sweep.py`):** Added expanded sweep telemetry,
  crash recovery, `list`/`play`/`played`/`vouch` commands, and automated sweep failure clustering.

### Documentation and attribution

- [Using xbemu](using.md) | [Status](status.md) | [Features](features.md) |
  [Performance](performance.md) | [Architecture](architecture.md) | [Savestates](savestates.md) |
  [Releasing](releasing.md)
- Credits and GPL-3.0-or-later lineage: [Attribution](../ATTRIBUTION.md)
- Live per-game test results: [compatibility database](https://emuforge.org/emulators/xbemu/compatibility/)

## 0.1.7

Same emulation and `forge` `33bd5a5` upgrades as 0.1.6 (whose tag did not publish because `tools/test_profile.py` required a sibling `../forge` checkout in CI).

- **macOS presentation and Android pacing (`xb-gpu`, `xb-core`, `xbemu`):** zero-copy/staged GPU picture sharing on macOS, updated shared picture ring integration from `forge`, and Android ADPF `APerformanceHint` frame-pacing hints.
- **Shared mini-frontend pause menu:** standalone builds on desktop and mobile now use `forge-app`'s in-game pause overlay with 16-language localization (matching OS locale automatically), DPI-aware landscape and portrait layouts, savestate slot cards with thumbnails, and mouse, keyboard, gamepad, and touch navigation.
- **Cross-platform savestates (`forge-state` / `EMUFORG`):** picks up `EMUFORG` slot wrapping and section peek/skip for compatible savestates across standalone builds, the [emuforge frontend](https://emuforge.org/frontend/), and [emuserver](https://emuforge.org/server/).
- **Checks and documentation:** added `bins` smoke checks and `tools/test_profile.py` (skipping the sibling `../forge` import check when running standalone in CI) to `tools/check.sh`, and expanded documentation covering standalone, `emuforge` frontend (`xbemu-core`), and `emuserver` streaming.

## 0.1.6

macOS staged picture sharing, Android ADPF performance hints, shared picture ring, and the shared
`forge` `33bd5a5` 16-language mini-frontend pause menu.

- **macOS staged picture sharing and shared picture ring (`xb-gpu`, `xb-core`, `xbemu`):** adopted
  `forge`'s shared `forge-gpu-picture` ring and staged `IOSurface` picture sharing on macOS so
  frames present directly without extra CPU copies.
- **Android performance hints (`xb-core`, `xbemu`):** wired Android ADPF performance hint sessions
  for emulation threads so mobile devices sustain steady frame pacing.
- **Shared `forge` `33bd5a5` mini-frontend and savestates:** standalone builds now use the shared
  `forge-app` mini-frontend pause menu with 16 languages and automatic OS locale detection, DPI-aware
  landscape and portrait layouts, ten savestate slot cards with thumbnails, and
  mouse/keyboard/gamepad/touch navigation, alongside cross-platform `forge-state` / `EMUFORG`
  savestate handling.
- **Checks and documentation:** added `bins` binary verification and `tools/test_profile.py` unit
  tests to `tools/check.sh`, and updated documentation across standalone builds, the `emuforge`
  frontend, and `emuserver` streaming.

## 0.1.5

Pipelined zero-copy streaming for emuserver and updated shared core interface from `forge`.

- **Streaming from a server (`xb-gpu`, `xb-core`, `xbemu`):** upgraded Linux DMA-BUF presentation to a 3-slot 1-frame-late ring (`accepts_dmabuf_ring`, `dmabuf_push`, `dmabuf_wait`) so NV2A GPU rendering overlaps hardware video encoding on emuserver, with automatic fallback to synchronous DMA-BUF on ABI 0.4 hosts.
- **For front ends:** core interface 0.5 and latest `forge` shared updates.

## 0.1.4

Major AArch64 and Android performance improvements, zero-copy Vulkan-to-GLES presentation on
Android, and NV2A texture and barrier correctness fixes.

### Notable changes

- **AArch64 CPU JIT (`xb-cpu-interp`):** Added single-instruction direct block-to-block chaining
  with automatic unpatching on self-modifying code, page-table remaps, and trap-range changes;
  shrunk the indirect-branch lookup table to 256 KiB to stay L2-resident; and added inline
  zero-flag/condition evaluation (`JE`/`JNE`, `SETcc`, `ADD`/`INC`/`DEC`).
- **AArch64 MCPX audio (`xb-apu`):** Added an AArch64 Motorola DSP56300 JIT recompiler for the
  Global Processor (backed by `forge-jit-memory`), AArch64 NEON kernels for 8-point Lagrange
  resampling and 3D HRTF filtering, inline voice processing on Android to eliminate per-frame
  worker futex wakeups, hoisted HRTF lock acquisition, and bulk single-page ADPCM/PCM reads.
- **Zero-copy Android presentation (`xb-gpu`, `xb-core`, `xbemu`, `forge-app`):** Added
  `VK_ANDROID_external_memory_android_hardware_buffer` and `SYNC_FD` triple-buffered Vulkan
  compute-to-`image2D` export imported directly into OpenGL ES as RGBA `HardwarePicture` frames,
  eliminating CPU framebuffer readbacks and texture uploads on supported Android GPUs.
- **NV2A GPU fixes and TBDR barriers (`xb-gpu`):** Fixed software-decoded texture sign handling
  for bump/signed formats (`V8U8`, `Q8W8V8U8`, `V16U16`, `HILO16`), fixed missing inter-pass
  Vulkan memory barriers on tile-based mobile GPUs, and narrowed layout transition barriers from
  `ALL_COMMANDS` to layout-specific stage and access masks.
- **Android app and `forge` updates:** Picked up `KEEP_SCREEN_ON` during gameplay, updated
  landscape touch controls and stick-click buttons, integer scaling from launch, and Android
  background-resume fixes from `forge`.

### Documentation and attribution

- [Using xbemu](using.md) | [Status](status.md) | [Features](features.md) |
  [Performance](performance.md) | [Architecture](architecture.md) | [Savestates](savestates.md) |
  [Releasing](releasing.md)
- Credits and GPL-3.0-or-later lineage: [Attribution](../ATTRIBUTION.md)
- Live per-game test results: [compatibility database](https://emuforge.org/emulators/xbemu/compatibility/)

## 0.1.3

The same emulation as 0.1.2. A game streamed from an emuforge server is encoded where the GPU drew it.

- **Streaming from a server:** where emuserver streams the game, each frame goes to the GPU's video encoder
  where it was drawn, as a Linux dmabuf, and is not read back. The app's own window is as before.
- **For front ends:** core interface 0.4 (`Screen::accepts_dmabuf` and `show_dmabuf`).

## 0.1.2

Discs from a server, and a fix for Android.

- **Discs from a server:** the emuforge app reads a disc image as it is needed and does not download it
  first.
- **Fixed on Android:** vertices that were damaged on their way to the GPU.
- **Smaller downloads:** the Linux programs, libraries and AppImages have no debug information. CI keeps
  it apart, for reading crash reports.
- **Every button has a default key,** also one that a gamepad does not have.
- **For front ends:** core interface 0.3. A page is told the exact shape of the picture, so a game in a
  browser looks as it does in the app.

## 0.1.1

Maintenance release fixing Android dynamic core loading for `xbemu-core`.

### Notable changes

- **Android `forge-c` core (`libxbemu_core.so`):** Updated `forge` to define the Android
  `android_main` stub in `forge_c::export!`, eliminating the unresolved `android_main` symbol that
  prevented `emuforge` from loading the bundled `xbemu` core via `dlopen` on Android.
- **Shared `forge` updates:** Picked up `forge-c` dynamic core caching, save-load deduplication,
  and idle gamepad sleep improvements from `forge`.

### Documentation and attribution

- [Using xbemu](using.md) | [Status](status.md) | [Features](features.md) |
  [Architecture](architecture.md) | [Savestates](savestates.md) | [Releasing](releasing.md)
- Credits and GPL-3.0-or-later lineage: [Attribution](../ATTRIBUTION.md)
- Live per-game test results: [compatibility database](https://emuforge.org/emulators/xbemu/compatibility/)

## 0.1.0 - Alpha baseline

First alpha baseline release of xbemu, a pure-Rust original Xbox emulator core and standalone
app. xbemu boots original Xbox games and homebrew directly from a disc image with no BIOS or
dashboard required because the Xbox kernel (`xboxkrnl.exe`) is reimplemented on the host.

This is an alpha baseline release intended to establish a clean versioned starting point across
all supported desktop and mobile platforms. Expect rough edges in unimplemented kernel exports,
edge-case NV2A draw states, and platform-specific backends.

### Supported formats and hardware

- **Disc and executable formats:** CCI (single file and split sets), XISO, raw XGD1/2/3 `.iso`
  images, XDVDFS filesystem parsing, and XBE parsing/decryption.
- **CPU execution:** Pentium III x86-32 (x87, MMX, SSE) via three backends:
  - x86-64 translator (`xb-cpu-x64`, default on Linux x86-64) with zero-base guest memory,
    fault-based kick polling, inline scaled RDTSC, deferred FXSAVE, and direct MMIO site patching.
  - Portable Rust interpreter with an AArch64 JIT (`xb-cpu-interp`, default on Linux arm64,
    macOS arm64, iOS arm64, Android arm64, and Windows x86-64).
  - Linux x86-64 KVM developer backend (`xb-cpu-kvm`, opt-in via `XBEMU_CPU=kvm`).
- **Memory and HLE kernel:** 64 MiB (retail) and 128 MiB (debug kit) unified guest RAM, 4 GiB
  software page table, synchronous per-page `WriteTracker`, 219 implemented kernel function
  exports (plus 34 data exports and 36 stand-ins), scheduler, SEH, virtual/contiguous/pool memory,
  EEPROM generation, crypto, `XLaunchNewImage` in-process warm restarts, and inductive wait-loop
  proving.
- **Pure-Rust NV2A GPU (`xb-gpu`):** Register front end, vblank/PTIMER timing, push-buffer and
  Kelvin 3D decoder, fixed-function / VSH / PSH GLSL 4.50 code generation, pure-Rust GLSL-to-SPIR-V
  compiler, and `ash`-based Vulkan 1.1+ renderer with 1x to 4x render scaling, forced anisotropy,
  optional FXAA (`forge-extra-aa`), GPL/async pipeline caching, and host-memory zero-copy import
  where supported.
- **Pure-Rust MCPX APU (`xb-apu`):** 256-voice voice processor (ADPCM-XQ, 8-point Lagrange
  resampling, SVF/ParaEQ/I3DL2/3D HRTF), Motorola DSP56300 Global Processor and Encode Processor
  with x86-64 GP JIT recompiler, scatter-gather DMA, and 48 kHz stereo and 5.1 output.
- **Storage and peripherals:** DVD drive (`\Device\CdRom0`), hard disk partitions
  (`Partition0`..`Partition9`, per-title cache partitions `Partition3`..`Partition5`), USB OpenHCI
  1.0 controller, 4-port root hub, up to four XID gamepads with analog buttons/triggers and dual
  rumble, ACPI/GPIO ports, AC'97 codec interface, and nvnet link-down stub.

### App and core features

- Shared `forge-app` standalone interface with gamepad and keyboard overlay menu, aspect ratio
  and VSync controls, screenshots, customizable button mappings, and live-applied settings where
  hardware permits.
- Ten LZ4-compressed versioned `forge-state` savestate slots with thumbnails and cache-partition
  deduplication that never overwrite player saves on `Partition1`.
- Default-built FXAA post-processing extra (`forge-extra-aa`), `--control` Unix socket mode,
  `--core` stdin/stdout JSON mode, dynamic `forge-c` core (`xbemu-core`), and headless
  compatibility lab (`xbemu-lab`).

### Published platforms and artifacts

All artifacts carry GitHub build provenance attestations (`gh attestation verify --signer-repo emuforge/forge`) and SHA-256
checksums (`SHA256SUMS`):

- **Linux x86-64 and arm64 (glibc 2.28+ and musl):** AppImage, `.tar.gz` standalone bundle,
  `xbemu-lab` tarball, and dynamic `forge-c` core (`libxbemu_core.so`).
- **macOS arm64 (Apple silicon, macOS 12+):** `.app` bundle with bundled MoltenVK and dynamic
  `forge-c` core (`libxbemu_core.dylib`).
- **iOS arm64:** Unsigned/ad-hoc `.ipa` with bundled `MoltenVK.framework` for sideloading and
  `xbemu_core.framework` zip.
- **Windows x86-64:** Portable `.zip` with static MSVC CRT and dynamic `forge-c` core
  (`xbemu_core.dll`).
- **Android arm64:** Signed `.apk` and dynamic `forge-c` core (`libxbemu_core.so`).

### Known limitations

- No libretro core or WebAssembly build is offered (see [Status](status.md)).
- Windows x86-64 uses the portable interpreter rather than the Linux-only x86-64 translator;
  Intel macOS (`x86_64`) is not built.
- MoltenVK on macOS and iOS lacks point-mode polygons, sampler LOD bias, and wide lines.
- Savestates are refused for titles that modify their own page directory or IDT, and KVM
  savestates are not interchangeable with translator or interpreter savestates.
- Networking (nvnet always reports link down), memory units, Xbox Communicator headset, and
  CHD/extracted-folder disc loading are not implemented yet.

### Documentation and attribution

- [Using xbemu](using.md) | [Status](status.md) | [Features](features.md) |
  [Architecture](architecture.md) | [Savestates](savestates.md) | [Releasing](releasing.md)
- Credits and GPL-3.0-or-later lineage: [Attribution](../ATTRIBUTION.md)
- Live per-game test results: [compatibility database](https://emuforge.org/emulators/xbemu/compatibility/)

## 0.0.1

Early pre-alpha infrastructure tag establishing automated GitHub release packaging (including the
Linux `xbemu-core` dynamic `forge-c` zip alongside standalone bundles) prior to the pure-Rust
GPU/APU rewrite and iOS/macOS/Windows/Android rollout.

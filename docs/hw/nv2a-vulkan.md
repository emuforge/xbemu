# NV2A Vulkan renderer and write barriers

This page describes the pure-Rust Vulkan rendering backend (`src/vk/`), write-tracking barriers
(`src/hle/`), and front-end picture sharing (`src/share.rs`) in `crates/xb-gpu`. All Vulkan calls
go through `ash` with no C/C++ dependencies and no swapchain owned by the core.

## Command handoff: SPSC ring and 64 MiB upload arena (`src/hle/ring.rs`)

`hle-pb` (push-buffer decoder) and `hle.render` (Vulkan recorder) never share mutable Vulkan state
directly. They communicate through two lock-free/bounded structures:

- **Upload staging arena (`Arena` / `ArenaReader`, 64 MiB):** A timeline-tagged ring allocator
  (`ArenaAlloc`) carrying vertex data, index data, staged textures, and constant payloads from
  `hle-pb` to `hle.render` with zero-copy slice handoff, mark/retag support, and automatic
  retirement once GPU submissions pass each block's timeline value.
- **SPSC command ring (`cmd_ring`):** Lock-free bounded queue of typed `HleCmd` records (draws,
  clears, blits, copies, flips, visibility queries, readbacks, fences) with **lookahead inspection**
  so `hle.render` can kick off async pipeline compilations for upcoming draws before reaching them.

## Vulkan device, capabilities, and quirks (`src/vk/dev.rs`, `quirks.rs`, `compat.rs`)

`VkDevice` dynamically loads the host Vulkan loader (`libvulkan.so.1`, `vulkan-1.dll`, or bundled
`libMoltenVK.dylib` on macOS), selects the physical device (`XBASED_GPU=N` overrides default), and
probes `GpuCaps` and `GpuQuirks` (overridable via `XBASED_HLE_CAPS` and `XBASED_HLE_QUIRKS`):

- **Vulkan 1.1 compatibility (`compat.rs`):** Supports Vulkan 1.3 core features (`dynamic_rendering`,
  `synchronization2`, `timeline_semaphore`), KHR extensions, and automatic Vulkan 1.1 fallbacks
  (cached `VkRenderPass`/`VkFramebuffer` objects, Vulkan 1.0 barrier translation, `vk::Fence`
  timeline fallback, fixed-slot descriptor layouts when bindless is absent, and `set = 3` push
  SSBOs when push-constant limits are small).
- **Driver crash guard (`DrvCrashTracker`):** Tracks repeated driver crashes during pipeline/GPL
  compilation and automatically disables GPL on drivers that fail.
- **Per-driver quirks (`quirks.rs`):** Detects known driver workarounds automatically, including
  re-recording dynamic vertex input after pipeline binds on stock Qualcomm Adreno drivers
  (`VI_AFTER_PIPELINE`), Mali depth/push-descriptor workarounds, and Turnip depth/blend resets.
- **macOS / MoltenVK portability:** Enables portability enumeration and adapts to MoltenVK's known
  gaps (no point-mode polygons, no sampler LOD bias, no wide lines).

## Zero-copy guest RAM and UMA write barriers (`src/hle/mem.rs`, `uma.rs`, `src/vk/guest_ram.rs`, `timeline.rs`)

- **`GuestRamVk` (`guest_ram.rs`):** On x86-64 integrated GPUs exposing
  `VK_EXT_external_memory_host` (such as Intel iGPUs), imports `xb-mem`'s guest RAM directly as a
  `VkBuffer` so vertex/index reads need no staging copy (`XBEMU_GPU_RAM_COPY=1` forces staging for
  testing). Discrete GPUs and Android / AArch64 hosts (where imported host pointers are not
  hardware cache-snooped by the GPU without ARM64 cache-line maintenance) stream through
  persistently mapped `MappedBuffer` staging buffers that prefer `HOST_COHERENT` memory and fall
  back to `nonCoherentAtomSize`-aligned flushes/invalidates (including full indexed vertex spans
  and `DrawMore` continuations) when only non-coherent memory is available.
- **`UmaTable` (`uma.rs`) and `Barrier` (`hle/mem.rs`):** Tracks guest physical memory ranges for
  all active GPU surfaces and textures alongside per-page (4 KiB) GPU timeline high-water marks
  (`PageUse`, `PageFree`):
  - **First-write barrier (`first_write`):** Before `guest-cpu` overwrites a clean page still
    referenced by an in-flight GPU submission (`PageUse`), `Barrier` waits for that timeline value
    (bracketing the wait with `GpuHost::guest_hold` so waits past 8 ms freeze guest time).
  - **Render-target guard and stale readback (`stale_neighbour`, `stale_access`):** Pages whose
    newest image lives in a Vulkan render target are marked `no_access`. If guest code touches an
    unrelated byte on the same 4 KiB page, `stale_neighbour` can emulate the access on the host
    without forcing a readback (or reopen hot neighbour pages). If guest code accesses actual
    render-target pixels, `stale_access` triggers a GPU readback onto `hle.timeline`, waits for
    completion, marks the pages landed (`mem_landed`), reopens access, and retries the instruction.
- **`hle.timeline` (`timeline.rs`) and `retire.rs`:** Advances the GPU completion timeline (via
  timeline semaphore or fence fallback), runs queued readback landings (linear, swizzled, or raw
  byte copies into `GuestMem`), and destroys retired Vulkan resources once their stamped timeline
  value completes.

## Rendering engine, surfaces, and special passes (`src/vk/back.rs`, `draw.rs`, `surf.rs`, `batch.rs`, `zread.rs`)

| Module | Responsibility |
|---|---|
| `back.rs` | Owns the `hle.render` thread, drains `HleCmd`, manages lazy dynamic-rendering pass open/close, deferred `ZWrite` settling, occlusion visibility queries, live render-scale rebuilds, and clean shutdown |
| `surf.rs` | `SurfPool`: maps Xbox `X_D3DFORMAT` to Vulkan formats/swizzles, manages render targets (`VkSurf`) and sampled textures (`VkTex`) at `1x`..`4x` render scale, paces parked texture destruction via token-bucket reaping, records layout transitions, resolves blits and byte copies |
| `draw.rs` | `DrawEngine` & `DrawPipeBuilder`: bindless (`uTex2D[]`/`uSmp[]`/`uTexCube[]`/`uTex3D[]`) or fixed-slot descriptors, dynamic constant UBOs (`set = 1`), framebuffer-fetch / depth-equal input attachments (`set = 2`), sampler deduplication with forced anisotropy override |
| `batch.rs` | Coalesces consecutive non-indexed triangle/line strip draws sharing identical state into a single 32-bit indexed draw with `0xFFFF_FFFF` primitive-restart indices (or even-aligned degenerate bridge triangles when `extendedDynamicState2` is unavailable) |
| `zread.rs` | Embedded GLSL passes compiled via `spv.rs`: `ZRead` (pack D24S8/D16 depth-stencil into a 4-channel or 16-bit color surface), `ZWrite` (write color words back into depth + 8 per-bit stencil passes without shader stencil export), and `scale x scale` box downsample to guest resolution |
| `gamma.rs` | Embedded GLSL passes mapping presented surfaces through the 256-entry Xbox RGB DAC gamma LUT and compositing color-keyed `PVIDEO` overlays |

## Pipeline caching, GPL, and async compilation (`src/vk/pcache.rs`, `gpl.rs`, `pipeasync.rs`)

| Layer | Mechanism |
|---|---|
| On-disk persistence (`pcache.rs`) | Stores per-title `VkPipelineCache` blobs (`cache/hle_pipeline_cache/`, written asynchronously off the render thread and keyed on driver shader mark), append-only `HSPK` SPIR-V packs (`cache/hle_spirv/`), and recorded `PipelineRecipe` lists (`cache/hle_pipelines/`) keyed by deterministic 64-bit XXH64 hashes |
| Graphics Pipeline Library (`gpl.rs`) | When `VK_EXT_graphics_pipeline_library` with fast linking is available (and not disabled via `XBASED_HLE_GPL=0` or driver quirks), splits pipelines into four reusable library parts (vertex input, pre-rasterization shaders, fragment shader, fragment output) with generation-safe teardown across threads and fast-linking without cross-stage re-optimization |
| Async workers & prewarming (`pipeasync.rs`, `hle.uberwarm`) | Prewarms uber-shader SPIR-V and GPL libraries at boot, prebuilds recorded title recipes in parallel when `Prebuild shaders` is on, and compiles newly encountered pipelines in priority-ranked order on background workers while `PipeMode::Hybrid` draws immediately with uber-shader stand-ins (and falls back to uber when a driver crashes on a specialized shader) |

## Display ring and front-end presentation (`src/vk/display.rs`, `src/share.rs`)

- **Quad-buffered `DisplayRing` (`display.rs`):** Holds up to four display images, supporting paced
  and immediate (`present_late`) promotion, oldest-frame dropping under backpressure, consumer
  pinning (`acquire_front`/`release_front`), gamma sequence tracking, and lock-free front-frame
  waker notifications (`Core::set_frame_waker`).
- **Single-pass presentation (`share.rs`):** When a front end requests a picture, `share.rs` runs
  one Vulkan compute pass over the newest front frame on the renderer's queue, applying optional
  FXAA 3.11 Quality (`forge-extra-aa`) followed by the console's 256-entry RGB gamma ramp, and
  outputs top-down 8-bit RGBA:
  - **Zero-copy GPU sharing (`Core::shared_picture` on Unix, `Core::ahb_picture` on Android):**
    On Unix, exports shared Vulkan buffers and semaphores as opaque file descriptors imported
    directly by `forge-app`'s OpenGL context when `Core::gpu_uuids` confirms matching device and
    driver. On Android, exports triple-buffered `R8G8B8A8_UNORM` `AHardwareBuffer` images (written
    directly via compute `image2D`) and `SYNC_FD` fences through
    `VK_ANDROID_external_memory_android_hardware_buffer`, `VK_EXT_queue_family_foreign`, and
    `VK_KHR_external_semaphore_fd` so `forge-app` samples them via `EGLImage` without CPU readback.
  - **Host memory readback (`Core::read_picture`, `Core::read_picture_now`):** Copies the compute
    pass output into host-mapped staging memory when GPU sharing is unavailable or in headless
    front ends (`xbemu-lab`).
  - If the front frame, FXAA toggle, and gamma ramp sequence are unchanged since the last call,
    the pass is skipped cleanly.

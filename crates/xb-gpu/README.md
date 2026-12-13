# xb-gpu

The NV2A graphics processor: the register front end, push-buffer decoder,
NV2A shader compiler, and Vulkan renderer, all in pure Rust.

## Owns

- The 16 MiB register window at physical `0xFD00_0000` (`Gpu::mmio_read`,
  `Gpu::mmio_write`), the GPU's interrupt line (`Irq::Gpu`), the vertical
  blank, PTIMER's alarm and flip pacing (`src/nv2a.rs`, `src/timing.rs`,
  `src/regs.rs`).
- The pure-Rust push-buffer decoder, write barrier, texture swizzle/unswizzle,
  NV2A vertex-program CPU evaluator, GLSL 4.50 generators, zero-dependency
  GLSL-to-SPIR-V compiler, and `ash`-based Vulkan renderer (`src/hle/`,
  `src/pb/`, `src/tex.rs`, `src/vsh_cpu.rs`, `src/shader/`, `src/vk/`,
  `src/engine.rs`). Reaches the machine only through `GpuHost` (`src/host.rs`).
- The picture for the front end, which draws it itself (`src/share.rs`): one
  compute pass over the newest front frame, with FXAA when it is on and the
  display's gamma ramp, into buffers that the front end's OpenGL imports
  (`Gpu::shared_picture`, exported as file descriptors) or into memory the
  host reads (`Gpu::read_picture`, one call late, and
  `Gpu::read_picture_now`), and the waker that says when there may be a new
  one (`Gpu::set_frame_waker`).
- Presentation settings, overlay image validation, and frame-rate counters
  (`src/present.rs`).

`docs/hw/nv2a-front.md` describes the register front end and the host
interface.

## Invariants

- **One active `Gpu` per process at a time.** `Gpu::new` fails with
  `GpuError::AlreadyCreated` while another `Gpu` is active. `Gpu::shutdown`
  (also run on `Drop`) stops decoding, timers, and the Vulkan render thread,
  saves the shader caches, destroys all Vulkan resources, and releases the
  singleton slot.
- **Titles can follow each other in one `Gpu`.** `Gpu::write_back` puts what
  the GPU drew in guest memory, `Gpu::title_stop` ends the decoder and sets the
  registers as at power-on, and `Gpu::title_start` takes the next title on the
  existing Vulkan device. `Gpu::save_caches` writes the caches after a stop, as
  `Gpu::shutdown` does.
- The RAM pointer given to `Gpu::new` must remain valid until `Gpu::shutdown`
  completes.
- The display's gamma ramp is applied by the consumer (`src/share.rs`), not
  baked into the display ring images.
- The register file is only ever accessed through atomics; narrow guest
  writes are read-modify-write of the containing word.
- Host clock values exchanged with the renderer are `CLOCK_MONOTONIC`
  nanoseconds (`src/os.rs`).
- `GpuHost` methods are called from the renderer's threads at any time and
  must not block on the GPU.

## `unsafe`

Allowed (the crate calls Vulkan via `ash` and takes a raw guest RAM pointer).
Every `unsafe` block has a `// SAFETY:` comment and every `unsafe fn` has a
`# Safety` section.

## Runtime prerequisites

- Pure Rust build with no C/C++ compiler, CMake, or third-party source fetch
  required.
- At run time: a Vulkan loader (`libvulkan.so.1`; on macOS
  `libvulkan.1.dylib` or bundled `libMoltenVK.dylib`) and a Vulkan 1.1+ driver.

## Tests

```
cargo test -p xb-gpu
```

- Unit tests (`src/`): register semantics, interrupt line, vblank counting
  and the alarm with an injected clock and a mock decoder, display-lock and
  flip-slot timing, texture swizzle/unswizzle, VSH CPU execution, GLSL shader
  generation and SPIR-V compilation, write barriers, command ring, push-buffer
  decoding, Vulkan quirk/capability detection, timeline/landing, and pipeline
  caches.
- `tests/headless.rs`: starts the renderer on the host's Vulkan device
  through the public API with a mock machine, exercises restarts, and shuts it
  down. Prints `SKIPPED` and passes if there is no usable Vulkan device.
- `tests/shared.rs`: places test pictures in the display
  (`Gpu::show_test_picture`, from the `testing` feature) at render scales 1
  and 2, with and without FXAA and a gamma ramp, verifying pixel output and
  cross-device opaque FD buffer/semaphore sharing.

Renderer environment switches: `XBASED_GPU=N` picks the Nth Vulkan device;
`XBASED_HLE_CAPS` and `XBASED_HLE_QUIRKS` override detected Vulkan caps/quirks.

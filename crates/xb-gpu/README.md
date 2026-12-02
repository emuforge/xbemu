# xb-gpu

The NV2A graphics processor: the register front end in Rust and the
push-buffer renderer as vendored C (Vulkan).

## Owns

- The 16 MiB register window at physical `0xFD00_0000` (`Gpu::mmio_read`,
  `Gpu::mmio_write`), the GPU's interrupt line (`Irq::Gpu`), the vertical
  blank, PTIMER's alarm and flip pacing (`src/nv2a.rs`, `src/timing.rs`,
  `src/regs.rs`).
- The renderer, `vendor/xbased-hle` (C), built by `build.rs`, and its host
  interface `host.h`, implemented in `src/ffi.rs` and forwarded to the
  machine through the `GpuHost` trait (`src/host.rs`).
- The picture for the front end, which draws it itself (`src/share.rs`): one
  compute pass over the newest front frame, with FXAA when it is on and the
  display's gamma ramp, into buffers that the front end's OpenGL imports
  (`Gpu::shared_picture`, exported as file descriptors) or into memory the
  host reads (`Gpu::read_picture`, one call late, and
  `Gpu::read_picture_now`), and the waker that says when there may be a new
  one (`Gpu::set_frame_waker`). The pass is Rust (ash) on the renderer's
  device and queue. This is how the app and the lab take pictures.
- The old presenter (`Presenter`, `src/present.rs`, the vendored
  `vk/swapchain.c`): the picture letterboxed into a window of its own with an
  RGBA overlay over it. No front end uses it since the app moved to forge-app,
  and it is to be removed; `xb-core` makes the `Gpu` without a surface.

`docs/hw/nv2a-front.md` describes the register front end and the host
interface. `vendor/xbased-hle/README.md` and `PATCHES.md` describe the
vendored code.

## Invariants

- **One `Gpu` per process.** The renderer's state is C globals and it has no
  teardown. `Gpu::new` fails the second time. `Gpu::shutdown` stops decoding,
  the timers and presentation and saves the shader caches; the Vulkan device
  stays until the process exits.
- **Titles can follow each other in one `Gpu`.** `Gpu::write_back` puts what
  the GPU drew in guest memory, `Gpu::title_stop` ends the decoder and sets the
  registers as at power-on, and `Gpu::title_start` takes the next title. The
  vblank thread goes on, so it calls the decoder under `decoder_mu`, which a
  stop holds. `Gpu::save_caches` writes the caches after a stop, as
  `Gpu::shutdown` does. The shader caches stay the first title's: what the
  later ones add is prepared at its next start.
- The RAM pointer given to `Gpu::new` and the `GpuHost` stay in use for the
  life of the process.
- All foreign functions are declared in `src/ffi.rs`: what Rust calls in C,
  and every C symbol Rust exports. No other module declares `extern`.
- The display's gamma ramp is applied by whatever takes the frames (the
  presenter, or the pass of `src/share.rs`), never baked into them.
- A front end uses either the old presenter or the pictures of
  `src/share.rs`, not both: each holds and gives back the display's slots on
  its own. `xb-core` uses only the second.
- `mmio_read`, `mmio_write` and the `hle_host_*` functions do not allocate.
  The only lock on those paths is the one around evaluating the interrupt
  line (as in the C), and the DAC palette's on its byte writes.
- The register file is only ever accessed through atomics; narrow guest
  writes are read-modify-write of the containing word.
- Host clock values exchanged with the renderer are `CLOCK_MONOTONIC`
  nanoseconds (`src/os.rs`).
- `GpuHost` methods are called from the renderer's threads at any time and
  must not block on the GPU.
- Changes to vendored files are guarded by `XBEMU_HOST` and listed in
  `vendor/xbased-hle/PATCHES.md`.

## `unsafe`

Allowed (the crate calls C and takes a raw RAM pointer). Every `unsafe`
block has a `// SAFETY:` comment.

## Build prerequisites

- `clang` and `clang++` (or `CC`/`CXX`), `cmake`, `make` or `ninja`,
  `python3` (glslang's build), a C++ standard library to link (`libstdc++`).
- Third-party sources in `third_party/` (run `tools/fetch-deps.sh`, which
  needs `git` and network access) or in `XBEMU_DEPS_DIR`: Vulkan-Headers,
  volk, glslang, SPIRV-Reflect, xxHash, nv2a_vsh_cpu, at the reference's pins.
- At run time: a Vulkan loader (`libvulkan.so.1`; on macOS
  `libvulkan.1.dylib`, looked for also in `/opt/homebrew/lib` and
  `/usr/local/lib`) and a Vulkan 1.1+ driver (on macOS, MoltenVK).
  No Vulkan development package is needed to build (headers are fetched,
  the loader is opened at run time by volk).

The C is compiled with `-O3` in every cargo profile. `build.rs` reruns only
when a vendored file, a probe file of a dependency, `build.rs` or
`XBEMU_DEPS_DIR`/`CC`/`CXX` changes.

## Tests

```
cargo test -p xb-gpu
```

- Unit tests (`src/`): register semantics, interrupt line, vblank counting
  and the alarm with an injected clock and a mock decoder, display-lock and
  flip-slot timing, picture placement, frame counting.
- `tests/link.rs`: every exported `host.h` function and the renderer's entry
  points resolve in the final binary.
- `tests/headless.rs`: starts the renderer on the host's Vulkan device
  through the public API with a mock machine and shuts it down. Prints
  `SKIPPED` and passes if there is no usable Vulkan device.
- `tests/shared.rs`: pictures of its own in the display
  (`Gpu::show_test_picture`, from the `testing` feature, which the tests
  turn on and which only adds functions), taken by every path at render
  scales 1 and 2, with and without FXAA and a gamma ramp: the pixels are
  the frame through the ramp, FXAA changes only edges, and on a device that
  can share, a second Vulkan device imports the buffers and semaphores as
  OpenGL would and reads the same bytes. It runs on the device the renderer
  picks (`XBASED_GPU=N` for another); on one that cannot share (llvmpipe) it
  says so and checks the pixels alone.
- `examples/window.rs` (not run automatically): a window with the old
  presenter and a test overlay, no game. It goes with the presenter.
  `cargo run -p xb-gpu --example window -- --seconds 5 --resize --shot /tmp/shot.bmp`

Renderer debug switches are environment variables: the vendored C's own
(`XBASED_HLE_*`, `XBASED_GPU=N` to pick the Nth Vulkan device) and its
Android properties as `DEBUG_XBASED_<NAME>` (`debug.xbased.caps` is
`DEBUG_XBASED_CAPS`).

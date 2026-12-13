# NV2A front end, timing and display

`crates/xb-gpu` emulates the Xbox's NV2A graphics processor in pure Rust. It is split into three
layers documented across three pages:

1. **This page (`nv2a.rs`, `timing.rs`, `regs.rs`, `host.rs`, `engine.rs`):** the 16 MiB MMIO
   register window (`0xFD00_0000`), interrupts, vblank and PTIMER threads, flip pacing, and the
   `GpuHost` machine interface.
2. **[NV2A Kelvin 3D, shaders and textures](nv2a-shaders.md):** DMA push-buffer decoding (`pb/`),
   texture formats and swizzling (`tex.rs`), CPU vertex-shader evaluation (`vsh_cpu.rs`), and the
   pure-Rust GLSL 4.50 and SPIR-V shader compiler (`shader/`).
3. **[NV2A Vulkan renderer and write barriers](nv2a-vulkan.md):** the SPSC command ring, write
   barriers (`hle/`), `ash` Vulkan 1.1+ backend (`vk/`), pipeline caching, and presentation pass
   (`share.rs`).

## Register front end (`0xFD00_0000`, 16 MiB)

Direct3D is statically linked into every title and drives the NV2A register window directly. All
accesses are little-endian (1, 2, or 4 bytes at any offset, implemented atomically with
read-modify-write for narrow writes). Unlisted offsets act as plain storage returning the last
written value.

| Register | Offset | Read | Write |
|---|---|---|---|
| `PMC_BOOT_0` | `0x000000` | `0x02A000A1` | stored |
| `PMC_INTR_0` | `0x000100` | summary: bit 24 `PCRTC`, bit 20 `PTIMER`, bit 12 `PGRAPH` (each pending and enabled in its unit) | ignored |
| `PMC_INTR_EN_0` | `0x000140` | stored | stored; re-evaluates `Irq::Gpu` |
| `PFIFO_RUNOUT_STATUS`, `PFIFO_CACHE1_STATUS` | `0x002400`, `0x003214` | bit 4 (empty) when FIFO is idle, else 0 | stored |
| `PFIFO_CACHE1_DMA_PUSH` | `0x003220` | stored value with bit 4 (busy) set while FIFO is active | stored |
| `PFIFO_CACHE1_DMA_PUT` / `GET` | `0x003240` / `0x003244` | stored (`hle-pb` updates `GET`) | stored; writing `GET` resyncs `hle-pb` |
| `PFIFO_CACHE1_DMA_SUBROUTINE` | `0x00324C` | stored | stored; notifies `hle-pb` |
| `PVIDEO_BUFFER` | `0x008700` | stored | bits ORed in; bit 0 enables video overlay |
| `PVIDEO_STOP` | `0x008704` | stored | stored; bit 0 clears `BUFFER` and hides overlay |
| `PTIMER_INTR_0` | `0x009100` | bit 0: alarm pending | write 1 to clear |
| `PTIMER_INTR_EN_0` | `0x009140` | stored | stored; re-evaluates `Irq::Gpu` |
| `PTIMER_TIME_0` / `TIME_1` | `0x009400` / `0x009410` | guest time in ns (low word with bits 4:0 zeroed / bits 32..60) | stored |
| `PTIMER_ALARM_0` | `0x009420` | stored | stored; arms `nv2a-ptimer` |
| `PFB_CSTATUS` | `0x10020C` | physical RAM size in bytes (64 or 128 MiB) | stored |
| `PFB_WBC` | `0x100410` | `0` (writeback cache idle) | stored |
| `PGRAPH_INTR` | `0x400100` | stored (software trap bits set by decoder) | write 1 to clear; kicks `hle-pb` |
| `PGRAPH_INTR_EN` | `0x400140` | stored | stored; kicks `hle-pb` |
| `PGRAPH_INCREMENT` | `0x40071C` | stored | bit 1 advances flip-read counter in `PGRAPH_SURFACE` (bits 24..26 mod bits 28..30) and notifies decoder; not stored |
| `PGRAPH_FIFO` | `0x400720` | stored | stored; kicks `hle-pb` |
| `PCRTC_INTR_0` | `0x600100` | bit 0: vblank pending | write 1 to clear |
| `PCRTC_INTR_EN_0` | `0x600140` | stored | stored; re-evaluates `Irq::Gpu` |
| `PCRTC_START` | `0x600800` | stored | stored; selects displayed framebuffer physical address |
| `PCRTC_RASTER` | `0x600808` | scanline since last vblank: `0..524` (SD), `0..749` (720p), or `0..1124` (1080i) | stored |
| `PRMDIO` DAC palette | `0x6813C8`, `0x6813C9` | stored | byte writes: index, then R/G/B; completing entry 255 updates the gamma ramp |
| `NV_USER` `DMA_PUT` / `GET` / `REF` | `0x800040` / `44` / `48` | aliases `CACHE1` `DMA_PUT`/`GET`/`REF` | writes `CACHE1`; **writing `DMA_PUT` kicks `hle-pb`** |

FIFO/decoder behavior is active only in **push-buffer mode**, enabled by `Gpu::title_start` and
disabled on `Gpu::title_stop` / `Gpu::shutdown`. In push-buffer mode, "idle" means `DMA_GET == DMA_PUT`.

## The kick and interrupt line

- **Push-buffer kick:** A guest write to channel 0 `DMA_PUT` runs on `guest-cpu`. `Nv2a` notifies
  the decoder scout (`pushed(put)` for visibility-report gating), stores `DMA_PUT`, and wakes
  `hle-pb` (`put()`). The write returns without waiting on Vulkan, except that the decoder may
  invoke `GpuHost::frame_wait` for frame-latency pacing.
- **Interrupt line (`Irq::Gpu`, line 3):** Asserted when `(PMC_INTR_EN_0 & 1) != 0 && PMC_INTR_0 != 0`.
  Four threads can alter inputs (`nv2a-vblank`, `nv2a-ptimer`, `hle-pb` software traps, and
  `guest-cpu` ISR clears). All register updates and line evaluations serialize under one mutex so a
  stale level can never overwrite a newer one.

## Vertical blank, flips, and PTIMER

- **`nv2a-vblank` thread:** Runs on host `CLOCK_MONOTONIC` at 16.683333 ms (59.94 Hz) or 20 ms
  (50 Hz after `AvSetDisplayMode` selects a 50 Hz mode). Each tick sets `PCRTC_INTR_0` bit 0,
  increments the vblank counter (also read by MCPX GPIO port `0x80C0`), records the timestamp for
  `PCRTC_RASTER`, and notifies `hle-pb`. Missed ticks drop cleanly rather than bursting; pausing
  (`Gpu::set_paused(true)`) halts vblanks and restarts the phase grid on resume. Optional display
  vsync lock nudges vblank by at most 0.5 ms per frame when within 1% of a 1x..4x host refresh
  multiple.
- **Flips:** Direct3D flips via `PGRAPH_INCREMENT` (in its vblank handler) or via a software trap
  handler (for `IMMEDIATE` presents). `timing.rs` tracks flip target vblanks and minimum trap-flip
  spacing.
- **`nv2a-ptimer` thread:** Started lazily on the first write to `PTIMER_ALARM_0`. Reads guest time
  from `GpuHost::guest_time_ns` (which pauses while the guest is paused or in a long GPU hold) and
  fires `PTIMER_INTR_0` bit 0 when the low 32-bit nanosecond word reaches `ALARM_0` (and on each
  4.29 s wrap).

## The `GpuHost` interface and lifecycle

`xb-gpu` has zero knowledge of `xb-kernel` or `xb-cpu`; `xb-core` bridges it through `GpuHost`
(`crates/xb-gpu/src/host.rs`) and `MemEvents`:

| Group | Methods | Purpose |
|---|---|---|
| Guest VA memory | `va_read`, `va_write`, `va_store` | Lock-free reads/writes through `xb-core`'s shared copy of the guest page table (used for XBE headers and push-buffer/draw helpers) |
| Write tracking | `mem_dirty`, `mem_open`, `mem_test_and_clear`, `mem_set_dirty`, `mem_landed`, `mem_rearm`, `mem_noaccess` | Drives `xb-mem::WriteTracker` from decode, render, and timeline threads |
| `MemEvents` (tracker -> GPU) | `first_write`, `stale_neighbour`, `stale_access`, `host_wrote`, `unguard_range`, `freed`, `write_fence`, `wait_fence` | Synchronous barrier hooks invoked from `guest-cpu` faults and host RAM writes |
| Guest CPU & pacing | `kick`, `guest_hold`, `frame_wait`, `frame_flipped`, `frame_holds_timed_out`, `cpu_regs`, `code_changed` | Coordinates GPU-wait guest holds (clock runs for first 8 ms, freezes after) and frame latency |
| Guest time | `guest_time_ns`, `guest_to_host_ns` | Feeds `PTIMER_TIME` and `nv2a-ptimer` wake deadlines |

### Process lifecycle

1. **`Gpu::new` (once per process):** Enforces a single active `Gpu` via `GPU_ACTIVE`, initializes
   registers, `GuestMem`, `Barrier`, and timing threads. No Vulkan device exists yet.
2. **`Gpu::title_start`:** Reads XBE headers at `0x0001_0000` via `va_read`, creates (or reuses)
   the Vulkan instance/device, loads per-title shader/pipeline caches, spawns `hle-pb`,
   `hle.render`, `hle.timeline`, and pipe workers, and enables push-buffer mode.
3. **Restart (`XLaunchNewImage`) or title switch:** `Gpu::write_back` flushes GPU-only targets to
   RAM, `Gpu::title_stop` parks and stops `hle-pb` and resets NV2A registers to power-on values,
   and `Gpu::save_caches` persists pipeline caches. The next `Gpu::title_start` reuses the live
   Vulkan device.
4. **`Gpu::shutdown` (via `xb_core::before_exit`):** Stops all GPU threads, saves caches, destroys
   all Vulkan objects cleanly, and releases `GPU_ACTIVE`.

### Not implemented

- Uncapped frame-rate / early-vblank fast-forward modes (`FLIP_STALL` early vblanks) and per-title
  pace tables; vblank always runs at the active video mode's rate.
- Legacy swapchain-owned presenter (`SurfaceProvider` window presentation): every current front end
  consumes frames via `share.rs` (`shared_picture` or `read_picture`).

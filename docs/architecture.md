# Architecture

xbemu runs original Xbox games and homebrew straight from a disc image by reimplementing the
console's kernel (`xboxkrnl.exe`) on the host while emulating the hardware that statically linked
title libraries drive directly (NV2A GPU, MCPX APU, USB OHCI/XID, AC'97, and legacy ports). There
is no BIOS, no boot ROM, and no dashboard.

Unlike deterministic frame-stepped retro consoles, **the Xbox runs asynchronously on its own
threads** (guest CPU, GPU decode/render/vblank/timeline, APU frame thread, kernel clock, and I/O
workers). Most of xbemu's architecture exists to keep those threads coherent without locking hot
paths or leaking host latency into guest clocks.

## Crates and layers

Dependencies flow strictly downward from `apps/` through L3 to L0. Peer crates never depend on each
other; when a lower crate needs a machine service, it defines a trait that `xb-core` implements.

| Layer | Crate | Owns |
|---|---|---|
| L0 | `xb-types` | Shared constants, IRQ lines (`IrqHub`), memory traits (`PhysMem`, `Mapper`, `PageProtector`), settings, pad state, `forge-state` re-exports |
| L0 | `xb-formats` | CCI (single and split), XISO/raw disc images, XDVDFS, and XBE parsing/decryption |
| L0 | `xb-testkit` | Test helper that locates developer-supplied images in `titles/` |
| L1 | `xb-cpu` | Backend-neutral `Cpu`, `Bus`, `Context`, `Exit`, `Kicker`, and `RunFlags` contracts |
| L1 | `xb-mem` | 64/128 MiB physical `Ram`, 4 GiB software `AddressSpace`, `PhysAllocator`, and `WriteTracker` |
| L1 | `xb-fs` | Xbox object I/O namespace (`\Device\CdRom0`, `\Device\Harddisk0\Partition0..9`) over host files and discs |
| L2 | `xb-cpu-x64` | x86-32 to x86-64 binary translator (default on Linux x86-64) |
| L2 | `xb-cpu-interp` | Portable Rust x86-32 interpreter with AArch64 JIT (default on arm64 and Windows) |
| L2 | `xb-cpu-kvm` | Linux KVM hardware-virtualization backend (developer oracle) |
| L2 | `xb-kernel` | Host-side `xboxkrnl.exe`: export table, scheduler, sync objects, SEH, virtual/contiguous/pool memory, loader, crypto, wait-loop prover |
| L2 | `xb-devices` | USB OpenHCI 1.0 controller, 4-port root hub, XID gamepad, ACPI/GPIO ports, AC'97 codec interface, nvnet link-down stub |
| L2 | `xb-gpu` | Pure-Rust NV2A register front end, vblank/PTIMER timing, push-buffer/Kelvin decoder, shader compiler, and `ash` Vulkan 1.1+ renderer |
| L2 | `xb-apu` | Pure-Rust MCPX APU: registers, 256-voice VP, Motorola DSP56300 GP/EP cores with x86-64 and AArch64 GP JIT, scatter-gather DMA |
| L3 | `xb-core` | Machine assembly (`Core`), per-boot GPU/RAM ownership, `GpuHost`/`ApuHost`/`Bus`/`Platform` wiring, savestates, restarts |
| apps | `apps/xbemu` | Standalone app (`forge-app` wrapper, menu, controls, `--control`, `--core`, Android `NativeActivity`) |
| apps | `apps/xbemu-core` | Dynamic `forge-c` shared library (`emuforge.h`) for multi-system front ends |
| apps | `apps/xbemu-lab` | Headless compatibility lab for unattended sweeps, live sessions, and result packing |

## How it is joined

```text
                       Front end (forge-app / forge-c / xbemu-lab)
                                         |
                                    xb-core::Core
       +-------------------+-------------+---------------+-------------------+
       |                   |                             |                   |
  guest-cpu thread    xb-mem (RAM)                  xb-gpu (NV2A)       xb-apu (MCPX)
  - xb-cpu-*          - 64/128 MiB PhysMem          - nv2a-vblank       - apu.frame
  - xb-kernel         - WriteTracker                - nv2a-ptimer       - VP (256 voices)
  - xb-devices        - shared PageTable            - pb decode         - GP/EP DSP56300
    (OHCI/XID, ACI,        ^                        - hle.render (Vk)   - AudioSink
     ports, NIC)           |                        - timeline / pipe
       |                   |                             |                   |
  xb-clock / xb-io-* ------+---- IrqHub & Kicker --------+-------------------+
```

## Threads and ownership

| Thread | Created by | Owns / runs | Synchronization rules |
|---|---|---|---|
| Front end | Caller (`forge-app`, `forge-c`, `xbemu-lab`) | Window, input polling, menu, `Core` API calls, final presentation compute pass | `Core` methods never block on guest execution except pause/savestate handshakes |
| `guest-cpu` | `Core::boot` | `Cpu` backend, `Kernel`, `AddressSpace`, OHCI, AC'97, NIC, legacy ports | Sole thread allowed to run guest code, touch `Kernel`, or mutate guest mappings |
| `xb-clock` | `xb-kernel` | Adaptive 1 ms kernel clock ticks, timer/wait timeouts, device `tick` deadlines | Wakes `guest-cpu` via `WakeHandle` / `Kicker` |
| `xb-io-*` | `xb-kernel` | Blocking host file and disc reads for overlapped I/O | Touches host files only, never guest RAM directly; posts completions back to `guest-cpu` |
| `nv2a-vblank` | `xb-gpu` | Vertical blank cadence (59.94 Hz / 50 Hz) and scanline origin | Updates NV2A registers under lock, raises `Irq::Gpu`, notifies decoder |
| `nv2a-ptimer` | `xb-gpu` | NV2A `PTIMER_ALARM_0` one-shot/wrap alarms against guest time | Raises `Irq::Gpu` when guest time reaches alarm |
| `hle-pb` | `xb-gpu` | Reads DMA push buffer from guest RAM, decodes Kelvin methods, stages uploads into 64 MiB arena | Emits typed `HleCmd` records into SPSC ring; queries `GpuHost` write tracking |
| `hle.render` | `xb-gpu` | Consumes SPSC ring, builds/records Vulkan draws, manages surfaces and display ring | Never touches `Kernel`; accesses guest RAM through `GuestMem` / `GpuHost` |
| `hle.timeline` / pipe workers / `hle.uberwarm` | `xb-gpu` | Retires Vulkan timeline values, lands GPU readbacks into RAM, prewarms uber shaders and compiles async pipelines | Calls `GpuHost::mem_landed` / `mem_noaccess` |
| `apu.frame` (+ `apu.voice`, `apu.drain`) | `xb-apu` | Mixes 32-sample frames (1,500 Hz), runs GP/EP DSP56300, drives `AudioSink` | Reads/writes guest RAM by physical address, reports writes via `ApuHost::ram_written`, raises `Irq::Apu` |

Other threads reach `guest-cpu` in exactly two ways: asserting a level-triggered interrupt line on
`xb_types::irq::IrqHub` (which kicks the CPU), or enqueueing work / pause requests and waking the
CPU through `WakeHandle` (`xb_cpu::Kicker`). Because the console has one Pentium III processor,
there is one `guest-cpu` thread; guest threads are saved `xb_cpu::Context` frames switched by
`xb-kernel`'s scheduler.

## Clocks and timing

| Domain | Rate / period | Driven by | Notes |
|---|---|---|---|
| Guest time (`GuestClock`) | 1 ns resolution | Host `CLOCK_MONOTONIC` minus paused time and long GPU holds | Published via a seqlock for lock-free reads by GPU, APU, and devices; first 8 ms of a GPU hold still advance guest time |
| Pentium III TSC (`RDTSC`) | 733.333333 MHz | Derived from guest time (or inline scaled host invariant TSC on `xb-cpu-x64`) | Monotonic with guest time |
| ACPI PM timer / `KeQueryPerformanceCounter` | 3.375 MHz (`port 0x8008`) | Derived from guest time | Exact integer scaling from guest nanoseconds |
| Kernel clock tick | 1 ms (`CLOCK_PERIOD_NS`) | `xb-clock` thread | Adaptive: sleeps longer when idle or inside proven wait loops |
| NV2A `PTIMER` | 1 ns (low 5 bits zeroed on read) | `GuestClock` | Alarm fires on wrap (every ~4.3 s) once armed |
| NV2A vertical blank | 16.683333 ms (59.94 Hz) or 20 ms (50 Hz) | Host monotonic clock (`nv2a-vblank`) | Missed periods drop cleanly without burst catch-up; optional display-sync lock within 1% |
| MCPX APU frames | 32 samples per frame (1,500 Hz; 8 frames = 256-sample block = 5.33 ms) | Paced by `AudioSink` watermarks (48 kHz device clock) | `XGSCNT` tracks guest time; `guest_time_held` keeps it aligned across holds |
| AC'97 PCM-out advance | 960 bytes (240 stereo frames) per 5 ms | Guest time (`Aci::advance` via `Platform::tick`) | Advances BDL status and `Irq::Aci` without producing audio |

## Who can hold up whom

| Blocker | Blocked | Mechanism and reason |
|---|---|---|
| `xb-gpu` write barrier | `guest-cpu` | A guest store to a clean tracked page (`first_write`) or access to a guarded render target (`stale_access`) waits until the GPU finishes reading or landing that page; bracketed by `GpuHost::guest_hold` so waits past 8 ms freeze guest time |
| `xb-gpu` frame latency | `guest-cpu` | `DMA_PUT` write can request `GpuHost::frame_wait` to keep a title from running more than a frame ahead of the GPU |
| `xb-apu` GP DSP | `guest-cpu` | DirectSound mailbox-wait fixup traps into `Apu::mailbox_wait`, boosting the GP DSP to full-frame execution for up to 3 ms while polling the mailbox word |
| `xb-apu` voice lock | `guest-cpu` | Writing a voice method while `apu.frame` is mixing that voice waits for the voice lock |
| Front end (`set_running(false)`) | `guest-cpu`, then `xb-gpu` and `xb-apu` | Pause stops `guest-cpu` first (leaving GPU/APU alive so any in-flight barrier wait finishes), then pauses vblank and `apu.frame` |
| `xb-gpu` render thread | Decode thread | Bounded SPSC command ring and 64 MiB upload arena apply backpressure if the decoder outpaces Vulkan submission |
| `AudioSink` high watermark | `apu.frame` | Once queued audio reaches 4 device periods, `apu.frame` sleeps until the audio device drains |

## How subsystems talk

| Pair | Interface | Details |
|---|---|---|
| Guest code <-> `xb-kernel` | Trap range (`0x8FF0_0000..0x8FF0_1000`) | Loader patches XBE import thunks to `TRAP_VA + ordinal` (or guest-code fast stubs in `0x8002_2000`); execution returns `Exit::Trap`. Kernel callouts (threads, ISRs, DPCs, APCs, SEH) return via sentinels in the same range ([Kernel exports](hw/kernel-exports.md)) |
| `xb-kernel` <-> `xb-cpu-*` | `Cpu`, `Mapper`, `PageProtector`, `Kicker` | Kernel queues page-table updates and syncs them via `Mapper` before `Cpu::run`; `IrqHub` kicks the CPU when any line asserts ([CPU overview](hw/cpu.md)) |
| `xb-cpu-*` <-> `xb-devices` / `xb-gpu` / `xb-apu` | `xb_cpu::Bus` (MMIO and ports) | Physical MMIO routing in `xb-core/src/bus.rs` dispatches in order: NV2A (`0xFD00_0000`), APU (`0xFE80_0000`), OHCI (`0xFED0_0000`), AC'97 (`0xFEC0_0000`), NIC (`0xFEF0_0000`), then catch-all register file (`0xFE00_0000..0xFFFE_0000`) |
| `xb-mem` <-> `xb-gpu` | `WriteTracker` (`GpuHost::mem_*` and `MemEvents`) | GPU marks textures clean and render targets no-access; guest faults invoke `first_write` or `stale_access` synchronously on `guest-cpu` ([Memory](hw/memory.md)) |
| `xb-gpu` <-> `xb-core` | `GpuHost` + shared `PageTable` | `xb-core` mirrors every `Mapper` update into a thread-safe `PageTable` so renderer threads read guest virtual memory (`va_read`) without faulting or locking `Kernel` |
| `xb-apu` <-> `xb-mem` / `xb-gpu` | `GuestRam` + `ApuHost::ram_written` | APU reads/writes physical RAM directly and reports every write to `WriteTracker::set_dirty` so GPU texture/vertex caches stay coherent |
| `xb-kernel` <-> `xb-devices` / `xb-gpu` / `xb-apu` | `xb_kernel::Platform` | Abstracts display mode changes (`AvSetDisplayMode`), widescreen flags, NIC PHY calls, APU mailbox waits, RAM frees, and device ticks |

## Memory map summary

Full virtual/physical layout and tracking mechanics are in [Memory and write tracking](hw/memory.md)
and [Kernel exports](hw/kernel-exports.md). Layout invariants every crate relies on:

| Guest virtual range | Purpose |
|---|---|
| `0x0001_0000 .. 0x7FFE_0000` | Title XBE image (`0x0001_0000`) and `NtAllocateVirtualMemory` regions |
| `0x8000_0000 + pa` | Contiguous physical RAM window (`CONTIG_WINDOW`: 64 MiB retail or 128 MiB debug kit) |
| `0x8001_0000 .. 0x8003_0000` | Kernel area (PE export header, data exports, KPCR at `0x8002_0000`, IDT/GDT, fast stubs) |
| `0x8FF0_0000 .. 0x8FF0_1000` | Reserved unmapped trap range (`TRAP_VA`) |
| `0xD000_0000 .. 0xE800_0000` | Thread kernel stacks (64 KiB slots with guard pages) |
| `0xE800_0000 .. 0xF000_0000` | Relocatable kernel pool chunks past the initial 64 KiB |
| `0xF000_0000 + pa` | NV2A tiled/linear RAM mirror (128 MiB span; second 64 MiB aliases RAM read-only on retail) |
| `0xFD00_0000 .. 0xFE00_0000` | NV2A registers (16 MiB) |
| `0xFE00_0000 .. 0xFFFE_0000` | Peripheral MMIO (`0xFE80_0000` APU, `0xFEC0_0000` AC'97, `0xFED0_0000` OHCI, `0xFEF0_0000` NIC, catch-all) |
| `0xFFFE_0000 .. 0xFFFF_FFFF` | Reserved for KVM backend guest-virtual pages (guest physical `0xE000_0000..0xE040_5000` holds KVM page tables) |

## Step-by-step walkthroughs

### 1. A GPU draw and write-tracking barrier

1. Direct3D writes Kelvin draw methods into a push buffer in guest RAM and writes the new end
   pointer to `NV_USER` `DMA_PUT` (`0xFD80_0040`).
2. On `guest-cpu`, `Nv2a::mmio_write` notifies the decoder's scout (`pushed`), updates
   `PFIFO_CACHE1_DMA_PUT`, and wakes the push-buffer decode thread.
3. The decode thread parses the draw, calls `GpuHost::mem_test_and_clear` on referenced texture and
   vertex physical ranges (which write-protects those pages via `PageProtector`), stages any needed
   uploads into the 64 MiB arena, and pushes an `HleCmd` draw into the SPSC ring.
4. `hle.render` drains the ring, binds pipelines (or uber-shader stand-ins while async pipelines
   compile), records Vulkan draw commands, and marks the destination render target's physical pages
   no-access (`GpuHost::mem_noaccess(..., true)`).
5. If guest code later stores to a clean texture page, the CPU backend catches the host write fault
   and calls `Bus::page_fault` -> `WriteTracker::on_fault` -> `MemEvents::first_write`. If the GPU
   is still reading that page in place, `guest-cpu` waits (bracketed by `guest_hold`), then
   `WriteTracker` marks the page dirty, restores write access, and retries the guest instruction.
6. If guest code reads a render target whose newest pixels live only on the GPU, `stale_access`
   triggers a GPU readback landing to RAM, waits for its timeline value, reopens the page, and
   retries the read.

### 2. An in-process warm restart (`XLaunchNewImage`)

1. The title calls `HalReturnToFirmware` or writes launch data and invokes `XLaunchNewImage`,
   causing `Kernel::run` to return `TitleExit::Relaunch`.
2. `xb-core` stops register devices and drops the `Apu` (stopping rumble motors).
3. `Gpu::write_back` lands any GPU-only render targets back into guest RAM, and `Kernel::persisted`
   snapshots the launch data page and `MmPersistContiguousMemory` allocations.
4. `Kernel::retire` unmaps title address space and flushes pending I/O; `Gpu::title_stop` parks and
   stops the decoder and resets NV2A registers to power-on values.
5. `xb-core` clears IRQ lines, resets write tracking and RAM, invalidates translated CPU code,
   restores persisted allocations, boots the target XBE in a fresh `Kernel`, and calls
   `Gpu::title_start` and `Apu::start` on the existing Vulkan device and CPU backend.

### 3. An overlapped disc read

1. The title calls `NtReadFile` against a handle on `\Device\CdRom0` with an event or APC.
2. `xb-kernel` validates the handle and queues a read job onto an `xb-io-*` worker thread,
   returning `STATUS_PENDING` to the guest (unless synchronous).
3. If `Disc speed` is `Console`, the kernel models transfer pacing; in `Fast` mode it skips
   transfer delay while still blocking the requesting thread until the worker finishes.
4. The worker reads sectors from `xb-formats` (decompressing LZ4 CCI blocks if needed) into a host
   buffer without touching guest RAM, posts the completion to the kernel's queue, and calls
   `WakeHandle::wake`.
5. On `guest-cpu`, `xb-kernel` copies the buffer into guest virtual memory via `gm` (notifying
   `WriteTracker::host_store`), writes the `IO_STATUS_BLOCK`, signals the completion event or
   queues the APC, and resumes scheduling.

## Front-end API, pausing, and process lifetime

`xb-core::Core` is the single public entry point for every front end:

- `Core::boot` claims the process slot, opens the disc, spawns `guest-cpu`, boots the title, and
  returns once boot succeeds or fails.
- `Core::step(&pads)` updates controller state and returns `CoreState` without ever waiting.
- `Core::set_frame_waker` registers a callback invoked by `xb-gpu` whenever a new front frame is
  published.
- `Core::shared_picture` (zero-copy Vulkan-to-OpenGL FD export on Unix when `Core::gpu_uuids`
  matches the front end's GPU and driver), `Core::ahb_picture` (zero-copy Android `AHardwareBuffer`
  Vulkan-to-GLES export with `SYNC_FD` fences), `Core::picture` (an `IOSurface` that macOS shows
  from where it is, by `forge-gpu-picture`), or `Core::read_picture` / `Core::read_picture_now`
  (host memory readback) retrieves the post-processed picture after FXAA (if enabled) and the
  console's gamma ramp pass. Window scaling and overlays belong to the front end.
- `Core::set_running(false)` pauses `guest-cpu` first, waits until `Kernel::run` yields, and only
  then pauses NV2A vblank and `apu.frame`. Opening the `forge-app` menu uses this path so a guest
  waiting on the GPU cannot deadlock during pause.
- `Core::save_state`, `Core::save_state_into`, and `Core::load_state` serialize or restore the
  paused machine ([Savestates](savestates.md)).

**Same-process reload:** `xb-gpu` allows one active Vulkan device per process at a time.
`xb-core/src/process.rs` gates that slot with a per-boot `Claim` and owns the `Gpu`, `Ram`,
`IrqHub`, `WriteTracker`, and shared `PageTable` in `Arc<Process>`. On `Core::shutdown`,
`Claim::drop` stops the title, saves its shader caches, detaches `Link`, breaks internal `Arc`
cycles, and calls `Gpu::shutdown()` to join all renderer threads and destroy the Vulkan device
before releasing the slot and freeing guest RAM. Another title (including a different RAM size:
64 MiB retail or 128 MiB debug kit) can then boot cleanly in the same process with zero retained
threads, GPU memory, or guest RAM. Front ends may still call `xb_core::before_exit()` to mark
the process as exiting.

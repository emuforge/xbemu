# Architecture

## What the core is

A title is loaded straight from its disc image and run on a guest CPU. The Xbox
kernel (`xboxkrnl.exe`) is not guest code: its exports are implemented on the
host. Hardware the title's own statically linked libraries drive directly (the
NV2A GPU, the MCPX audio processor, the USB controllers) is emulated at the
level those libraries use it. There is no BIOS, no boot ROM and no dashboard.

## Threads

| Thread | Runs | Rules |
|---|---|---|
| guest CPU | guest code, kernel exports, device register handlers, interrupt dispatch | the only thread that touches the `Cpu`, the kernel state and the guest's address space. `xb-core` creates it at boot; the machine is built on it |
| GPU | the vendored renderer's decoder and Vulkan back end | talks to the machine only through the host interface in `xb-gpu` |
| APU | audio frames (voice processor, DSP) | reads and writes guest RAM by physical address |
| I/O workers | slow file and disc reads | complete requests back to the guest CPU thread |
| front end | window, input, audio output | calls the `xb-core` API, which never blocks it; in the standalone app this is forge-app's event loop thread, and there is no thread of the app's own that emulates |

Other threads reach the guest CPU thread in two ways only: asserting an
interrupt line (`xb_types::irq::IrqHub`), or queueing work and kicking the CPU
(`xb_cpu::Kicker`, through the kernel's `WakeHandle`). Pausing and stopping
are requests of that second kind (`RunControl`): the front end's thread asks,
`Kernel::run` returns on the guest CPU thread, and that thread waits to be
let go.

The console has one processor, so there is one guest CPU thread. Guest threads
are contexts the kernel's scheduler switches between.

## Memory

- **Physical RAM** is one shared memory object (`xb-mem`), 64 MiB on a retail
  console. The host always has a full, never-faulting view of it (`PhysMem`).
  The kernel, devices and the GPU use that view.
- **The guest's address space** is a page table the kernel maintains in
  `xb-mem` (one entry per 4 KiB page: physical address and flags). Every change
  is mirrored to the CPU backend through `xb_types::mem::Mapper`. The host side
  reads guest virtual addresses by walking that table into the physical view;
  it never dereferences a guest virtual address directly. The kernel's table
  belongs to the guest CPU thread; `xb-core` wraps the CPU backend and keeps a
  copy of what passes through `Mapper` that any thread may read (the
  renderer's threads read guest memory by virtual address).
- **Device registers** are pages mapped with `Mapper::map_mmio`; the CPU backend
  forwards each access to `xb_cpu::Bus`.
- **Write tracking.** The GPU needs to know which RAM pages the guest wrote
  (textures, vertex data). `xb-mem` keeps the per-page tracking state and uses
  `xb_types::mem::PageProtector`, which the CPU backend provides, to take write
  (or all) access away from the guest for a physical page. The guest's next
  access calls `Bus::page_fault`; the tracker records it, restores access and
  the instruction is retried. `PageProtector` is callable from any thread and
  is synchronous.

Layout facts every crate may rely on:

| Guest virtual | What |
|---|---|
| `0x0001_0000` | the title's XBE image |
| `0x8000_0000` | all of physical RAM, contiguous (`CONTIG_WINDOW + pa`) |
| `0xD000_0000` | kernel-allocated stacks and system memory |
| `0xE800_0000` | the kernel pool's pages past its first 64 KiB (its first range is in RAM's window); they move out of a contiguous block's way as virtual memory does |
| `0xF000_0000` | NV2A's view of RAM |
| `0xFD00_0000` | NV2A registers (16 MiB) |
| `0xFE00_0000` | the other devices' windows, mapped as one run up to `0xFFFE_0000`; an address no device below claims is a register file that holds what is written |
| `0xFE80_0000` | MCPX APU registers |
| `0xFEC0_0000` | AC'97 registers |
| `0xFED0_0000` | USB OHCI controller 0 |
| `0xFEF0_0000` | network controller |
| `0xFFFE_0000` | 3 pages reserved by the KVM backend; never mapped by the kernel |

Guest physical `0xE000_0000` to `0xE040_5000` is reserved by the KVM backend
(its page tables); no device sits there.

## CPU backends

`xb-cpu` defines the `Cpu` trait. Three backends implement it:

- **`xb-cpu-x64`** translates guest x86-32 code to x86-64 host code. It needs
  nothing from the host OS and is the backend on x86-64 Linux.
- **`xb-cpu-kvm`** runs the guest in a hardware VM, a developer option
  (`XBEMU_CPU=kvm`, `development.md`). Guest code runs natively, so x87, SSE
  and self-modifying code need no emulation; but every kernel call, device
  access and write-tracked page is a VM exit, and on the games measured it
  used as much of the CPU as the translator or more (Fuzion Frenzy's intro
  movie: 13.0 s of the guest thread in 30 s, the translator 11.8 s).
- **`xb-cpu-interp`** interprets guest code in portable Rust, with the
  guest's page table in software, so it runs on any host, whatever its
  architecture or page size. On AArch64 (macOS, Linux and Android) it
  compiles hot blocks to host code. It is the backend of every host the other two do not run on.

`Settings::cpu` chooses: `auto` is the translator on x86-64 Linux; `kvm` is
the developer option, which `XBEMU_CPU` also chooses for a run. On a host
without the translator, `auto` and `translator` both mean the interpreter.
The front end gives the settings at boot, so a run can use another backend
without changing what it saves (the standalone app's `--cpu`).

The backends are tested against each other: the same guest code and
initial context must give the same final context and memory.

### Kernel entry

The title calls kernel exports through its import table. The loader points each
import at an address in the **trap range**, a block of guest addresses the
kernel reserves (`Cpu::set_trap_range`). When the guest's instruction pointer
enters the range, `run` returns `Exit::Trap` with `eip` naming the export. The
kernel reads arguments from the guest stack, does the work, sets `eax`, pops the
return address and arguments, and resumes. The kernel also uses trap addresses
as return sentinels when it calls guest code (thread start routines, interrupt
service routines, DPCs, APCs).

### Interrupts

Devices assert lines on the `IrqHub`, which kicks the CPU. `run` returns
`Exit::Kicked`; if the guest has interrupts enabled the kernel dispatches the
connected service routine by building a call frame on the guest stack. If
not, the kernel resumes with `RunFlags::exit_when_interruptible`.

## Crates

| Crate | Owns |
|---|---|
| `xb-types` | shared vocabulary; savestates are encoded by forge's `forge-state` |
| `xb-formats` | CCI, XDVDFS, XBE parsing |
| `xb-testkit` | test support: finds the game images in the titles stash |
| `xb-mem` | RAM, page table, physical page allocator, write tracking |
| `xb-fs` | the Xbox I/O namespace over host files and the disc |
| `xb-cpu` | CPU interface |
| `xb-cpu-kvm` | KVM backend |
| `xb-cpu-x64` | translator backend |
| `xb-cpu-interp` | interpreter backend, with a code generator on AArch64 |
| `xb-kernel` | kernel exports, objects, scheduler, memory manager |
| `xb-devices` | OHCI, hub, XID pad, legacy ports, AC'97, NIC stub |
| `xb-gpu` | NV2A register front end (Rust) and the renderer (vendored C) |
| `xb-apu` | MCPX APU (vendored C) with a Rust interface |
| `xb-core` | the machine and the public API |
| `apps/xbemu` | the standalone app: forge-app with a thin layer over `xb-core` |
| `apps/xbemu-lab` | the compatibility lab: titles without a window, unattended or driven live |

### Vendored C

`vendor/xbased-hle` (the GPU renderer, about 40k lines) and `vendor/xbased-apu`
(about 25k lines) are the only C in the tree. Each is built by its crate's
`build.rs` and reached through one Rust interface. The renderer includes
nothing from the rest of xbased; it calls the machine through `host.h`, which
`xb-gpu` implements in Rust.

Both are to be replaced with Rust, piece by piece (`ROADMAP.md`).

## The menu

The menu is forge-app's (`forge-menu`), as in every emuforge emulator, and
not the core's. While it is open the front end stops the title
(`Core::set_running(false)`): the core asks the kernel to pause, waits until
the guest CPU has left `Kernel::run` (guest time then stands still), and only
then holds the GPU's vertical blank and the APU's frame thread, so a guest that
was waiting for the renderer is not left waiting. No new frame arrives then, and
forge-app draws the menu over the last picture.

## Front-end API

`xb-core` exposes one type that boots a disc image and runs it (`Core`). A
front end gives `Core::boot` the disc, the folders of the console's hard disk
and of the renderer's caches, the settings, the controller ports that are
plugged in and an audio sink. The core keeps no settings file, slots,
screenshots, menu or window: those are the front end's. The standalone app is
forge-app with a thin layer (`apps/xbemu`). The same program is a core for a
front end with `--core`, and scripts can control it with `--control`, both
forge-app's (`apps/xbemu/README.md`). `ROADMAP.md` has the modes still to come.

The console runs by itself, on its own threads. The front end:

- calls `Core::step` with the four ports' pads at least once a frame of the
  title's video mode, and when the renderer woke it; `step` never waits, and
  says whether the title still runs;
- gives `Core::set_frame_waker` a function that the renderer calls when a new
  picture exists;
- takes the picture: shared with its own GPU without a copy
  (`Core::shared_picture`, after `Core::share_pictures`, when
  `Core::gpu_uuids` names the device and driver that it draws with), or
  through memory (`Core::read_picture`, one call late, and
  `Core::read_picture_now` for a front end that looks now and then, such as the
  lab). FXAA and the console's gamma ramp are applied in that last pass;
  scaling to the window is the front end's;
- stops and lets the title go on (`Core::set_running`);
- saves and loads states: `Core::save_state` gives bytes that stand alone,
  `Core::save_state_into` keeps the hard disk files in a folder that the front
  end gives and names those it needs, and `Core::load_state` takes either, with
  that folder or none.

After `Core::shutdown` the front end can boot the same disc again or another, in
the same process: the renderer and the guest RAM are made by the first boot
and kept, and everything else (the CPU backend, the kernel, the APU, the
devices) is made anew. `xb_core::before_exit` stops the renderer before the
process ends. `crates/xb-core/README.md` has what is kept and when a title
needs a new process. The standalone app's data folder holds `hdd/` (the hard
disk's partitions), `eeprom.bin`, `cache/` (the renderer's caches) and
forge-app's files. `docs/development.md` has the layout and the hooks for
automated runs.

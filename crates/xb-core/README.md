# xb-core

Layer L3. The machine: it wires every other crate into a console, boots a
title from a disc image and runs it. `Core` is the one API a front end uses.

## What it owns

| Module | What |
|---|---|
| `lib.rs` | `Core` and the front-end API: the pads, pictures, pause and resume, settings, savestates, the statistics, shutdown |
| `guest.rs` | the guest-CPU thread: choosing the CPU backend, building the machine, booting the title, the run loop |
| `process.rs` | what a process keeps from one boot to the next: the renderer, the guest RAM, the interrupt hub, write tracking and the page table's shared copy, and the forwarders to the machine of the moment |
| `machine.rs` | the state every thread may reach (`Shared`) and the traits the leaf crates ask the machine to implement: `GpuHost` (`Link`), `ApuHost`, `TrackerEvents`, `RelocateHooks`, the devices' clock and vblank counter; the shared copy of the guest's page table |
| `bus.rs` | `xb_cpu::Bus` (registers by physical address, ports, the page-fault policy, the TSC) and `xb_kernel::Platform` |
| `disc_info.rs` | what a disc image holds, without booting it |
| `script.rs` | `XBEMU_SCRIPT`, timed button presses and plugs for automated runs |

## Public API

```rust
Core::boot(CoreConfig) -> Result<Core, BootError>
    // CoreConfig { disc, hdd, cache, settings: Settings, audio: Arc<dyn AudioSink>, pads_connected: u8 }
Core::step(&self, &[PadState; 4]) -> CoreState     // never waits
Core::set_running(&self, running)                  // stops the title, or lets it go on
Core::set_frame_waker(&self, Arc<dyn Fn() + Send + Sync>)   // called when a new picture exists
Core::gpu_uuids(&self) -> Option<(device, driver)>
Core::share_pictures(&self, on) -> Result<(), String>       // unix
Core::shared_picture(&self) -> Result<SharedPictures, String>   // unix; never copied
Core::read_picture(&self, &mut Vec<u8>) -> Result<Option<(w, h)>, String>      // one call late
Core::read_picture_now(&self, &mut Vec<u8>) -> Result<Option<(w, h)>, String>  // the lab
Core::title_wide(&self) -> Option<bool>;  Core::about(&self) -> String
Core::set_pad_connected(&self, port, connected);  Core::unplug_pad(&self, port)
Core::rumble(&self, port) -> Rumble
Core::settings(&self) -> Settings;  Core::set_settings(&self, Settings)
Core::save_state(&self) -> Result<Vec<u8>, String>              // stands alone
Core::save_state_into(&self, files: &Path) -> Result<(Vec<u8>, Vec<String>), String>
Core::load_state(&self, bytes, files: Option<&Path>) -> Result<(), String>
Core::info(&self) -> SessionInfo { title, title_id, cpu_backend }
Core::counters(&self) -> Counters { flips, guest_cpu_ns, restarts }
Core::shutdown(self)                           // also on drop; then a title can boot again
before_exit()                                  // stops the renderer for good, before the process ends

disc_info(&Path) -> Result<DiscInfo, String>   // the title on an image, without booting it
```

The console runs by itself; a front end calls `Core::step` at least once a
frame of the title's video mode and when the waker called it, and takes the
picture shared or through memory. The core has no menu, window, slots,
screenshots or settings file: the standalone app's are forge-app's
(`apps/xbemu`). One `Core` runs at a time in a process; after `Core::shutdown`
another boots, of the same disc or another (below, "Titles one after
another"). A front end calls `before_exit` after the last shutdown.

## Threads

| Thread | Made by | Does |
|---|---|---|
| front end's | the front end | every `Core` method, none of which waits for the title; the last pass of a picture is submitted on it |
| `guest-cpu` | `Core::boot` | owns the CPU backend, the kernel, the OHCI, AC'97, NIC and port devices; runs `Kernel::run` |
| the kernel's, the GPU's, the APU's | those crates | see their READMEs |

`Core::boot` returns after the guest-CPU thread has built the machine and
booted the title; a failure there is the boot's error. The two threads share
`machine::Shared` (an `Arc`): atomics, the write tracker, the kernel's
handles, the GPU, and the pause protocol (`RunState` under a mutex with a
condition variable). The renderer's timers and threads belong to the
process and outlive a boot.

## What boot does, in order

1. The folders the front end gave: the hard disk (the kernel keeps the EEPROM
   beside it, as `eeprom.bin`) and the renderer's caches.
2. Opens the disc, and claims the process (`process::claim`): RAM of
   `xb_kernel::ram_size_for` bytes, new for the first boot and the
   process's own after that.
3. On the guest-CPU thread: the CPU backend (`Settings::cpu`; Auto takes KVM when `KvmCpu::probe` and
   `KvmCpu::new` succeed, else the translator, and logs which and why); the
   process's parts (`process::for_boot`: made the first time, made ready
   for another title after that), with write tracking over the backend's
   `protector()`; the kernel's handles and `Shared`, which the renderer's
   `Link` is pointed at; then the kernel, the APU and the register-level
   devices.
4. Device windows mapped: the NV2A's 16 MiB at `0xFD00_0000`, and
   `0xFE00_0000..0xFFFE_0000` as one run (the KVM backend keeps the pages
   above).
5. `Kernel::boot`, `Kernel::sync_cpu` (so the renderer can read the XBE's
   headers through the page table), `Gpu::title_start`, `Apu::start`.

## Titles one after another

The renderer keeps its state in C globals and is made once in a process
(`xb-gpu`, "One `Gpu` per process"); it keeps the RAM pointer, the interrupt
hub and the `GpuHost` it was made with. So the first boot makes them and
`process.rs` keeps them for the life of the process: the `Gpu`, the guest
RAM, the `IrqHub`, the write tracker, the page table's shared copy
(`CpuShared`) and `Link`, the `GpuHost`. `Link` serves the renderer's hot
paths (guest memory by virtual address, write tracking) from the process's
own parts without a lock; its other calls (the guest's clock, kicks, the
frame-latency hold, `guest_hold`) go to the `Shared` of the boot that runs,
behind a read lock, and do nothing between boots. The hub's kick goes the
same way. Write tracking reaches the backend's page protection through a
forwarder.

Each boot makes everything else again: the CPU backend (a KVM VM, or a
translator), the kernel and its handles, `Shared`, the APU, the devices and
the pads. Taking the process (`process::for_boot`) zeroes RAM, clears the
page table's copy, lowers every line, applies the boot's settings to the
renderer and lets the vertical blank go again.

A boot is refused, with a reason, while another `Core` runs; after
`before_exit` or a renderer that failed (it lost the device, or a title
did not stop); when the title needs another amount of RAM than the
process's first (a debug kit's 128 MiB after a retail title's 64: the
renderer takes the size once). Those need a new process, and so does another
GPU device.

The renderer's caches stay in the first boot's folder, and are the first
title's ("Titles can follow each other" in `xb-gpu`'s README).

## A title restarts

`TitleExit::Relaunch` (`XLaunchNewImage`) boots the XBE that the launch data
page names, on the guest-CPU thread and in the same process
(`Machine::restart`). `Hardware` stays: the CPU backend, the write tracker,
the renderer and the kernel's handles, so `Shared` is as it was and a pause or
a stop asked for meanwhile is the next kernel's to take. The kernel, the APU
and the register-level devices are new. In order:

1. The devices and the APU end (a process has one APU). Motors stop.
2. `Gpu::write_back`, then `Kernel::persisted`: the kept memory and a copy of
   RAM, with what the GPU drew.
3. `Kernel::retire`: its mappings leave the CPU backend, and so does what the
   title changed of the processor's tables. The drives finish what they hold.
4. `Gpu::title_stop`. From here nothing of the old title lands in RAM.
5. The interrupt lines are lowered, every page is open and dirty, RAM is
   cleared, and translated code is dropped.
6. The boot above, from the kernel on, with the launch data page and what was
   kept. Guest time starts at 0.

A restart that fails is fatal. One more than `MAX_AT_ONCE` in a row, each
within `AT_ONCE` of the last and without a picture, ends the session with `CoreState::Relaunched`.
`Counters::restarts` counts them.

A savestate names its XBE. If another one runs, loading boots the state's
first, the same way but with nothing kept. What can be checked before that is
checked first, so that a refused state leaves the title as it was. `title_id`
in a state's header, and the slots' folder, are the disc's first title's.

## Invariants

- **The CPU backend, the kernel and the register-level devices are touched
  only on the guest-CPU thread.** Other threads use `Shared`.
- **The shared page table is what the CPU enforces.** `MachineCpu` wraps the
  backend and copies every `Mapper` call into `PageTable` before passing it
  on; nothing else writes that table. The renderer's reads by virtual address
  (`GpuHost::va_read`) walk it into RAM from any thread and never fault.
- **A page fault is the title's unless write tracking claims it.** No
  mapping, or an access the title's own protection forbids at an address that
  maps the faulting page: `Raise`. Otherwise `WriteTracker::on_fault` decides.
- **Register routing follows the reference** (`mmio.c`): the first window
  that holds the address, in the order NV2A, APU, OHCI, AC'97, NIC, then the
  catch-all register file over `0xFE00_0000..` (holds what is written, zero
  before). Of an access that reaches past a window's end the bytes inside go
  to the device one at a time and the rest read as ones. An address in no
  window reads as ones.
- **Pausing stops the guest first.** `request_pause`, wait for `Kernel::run`
  to return (the guest may be waiting for the renderer, which must keep
  working until then), then `Gpu::set_paused(true)` and `Apu::pause`. Guest
  time stands still while paused. Resuming goes the other way round.
- **Shutdown order:** the guest-CPU thread (stop and join; the kernel, CPU
  and devices are dropped there), the APU (stop, then dropped, so the next
  boot can make one), the motors, the frame waker; then the claim on the
  process ends (`process::Claim`): the vertical blank is held,
  `Gpu::title_stop`, `Gpu::save_caches`, `Link` points at no machine, write
  tracking has no backend and every page is open and untracked
  (`set_dirty`, `reset`), every line is lowered. `Gpu::shutdown` runs once, in `before_exit`. Write tracking's link to the
  renderer (`set_events`) is made with the renderer and stays.
- **One title at a time.** The claim on the process is taken in
  `Core::boot` before anything is made and given back after the guest CPU
  and the APU have stopped, on every way out.
- **The renderer makes no window.** It is made without a surface; a picture
  leaves it only through `shared_picture` and `read_picture`.
- `GpuHost::guest_hold` acts only on the guest-CPU thread (a thread-local
  marks it) and nests; the outermost pair brackets `GuestClock::hold_begin` /
  `hold_end`, and time left out is passed to `Apu::guest_time_held`.

## Settings that wait

The CPU backend and Widescreen (a title reads the console's flag when it
starts) are taken at the next boot. The render scale is applied at once: the
renderer makes its targets and textures again from guest memory. Everything
else applies while the title runs.

## Not done

- `GpuHost::frame_wait` (the renderer's frame-latency hold) only counts: the
  kernel has no hold-until-flip wait.
- `Apu::try_mmio_write`'s retry is not used: `xb_cpu::Bus::mmio_write` cannot
  ask for the store to run again, so a busy voice is waited for.
- `Platform::smbus` answers 0 (the kernel answers the devices titles ask for).
- `GpuHost::disc_stats` and `code_changed` keep their defaults.
- Hosts other than Linux x86-64: `guest::make_cpu` and the monotonic clock in
  `machine.rs` are the two host-specific places.

## `unsafe`

Allowed. On Linux, five blocks, each with a `// SAFETY:` comment: `Gpu::new`
and `GuestRam::new` (handing the RAM mapping to the C) and three libc clock
calls in `machine.rs`. macOS has its own thread clock and class calls.

## Logs

Target `core`, INFO: the translator in place of KVM and why, saved states and
pictures, restarts, and why the title ended. DEBUG: the data directory, the
disc, the boot, the first frame shown, pause and resume with
the guest's time, settings changes, a statistics line every five seconds, the
end of the session, the first 400 device register accesses in the reference's shape (`mmio: nv2a r+000100 -> 00000000 (4)`,
to compare with its register log) and page faults that are not write
tracking's.

## Tests

```
cargo test -p xb-core
cargo test -p xb-core --test title_session -- --nocapture
cargo test -p xb-core --test title_reload -- --nocapture
```

`tests/common/mod.rs` is the front end the title tests share: a boot without
a window, and a step with a picture through memory every 8 ms.

Unit tests cover the shared page table, the fault policy's table check, the
relocation hooks, register routing, the register file and the script.
`tests/title_session.rs` boots a real title through the public API without a
window (it needs `/dev/kvm` or the translator and a Vulkan device), waits for
a steady frame rate while it takes pictures through memory, stops it and lets
it go on, and shuts down. It passes
with a printed note when the titles stash has no `halo-ce`
(`titles/README.md`). `tests/title_reload.rs` boots titles one after another
in one process (Fuzion Frenzy twice, Halo on the translator, Chicago
Enforcer with its restart) and sees each show pictures; it checks that no
second title boots beside one, that a shut-down title leaves no thread
behind, and that nothing boots after `before_exit`. It needs `fuzion-frenzy`,
`halo-ce` and `chicago-enforcer`. Each test file is one test: a process
runs one title at a time.

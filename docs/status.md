# Status

What works today and what does not. `ROADMAP.md` says where the project is
going.

xbemu is early. Linux x86-64 is the first platform; macOS on Apple silicon
builds and runs a title through MoltenVK, not yet at full speed everywhere.
What titles do
on it is on [emuforge.org](https://emuforge.org/emulators/xbemu/compatibility/).

## What works

| Area | State |
|---|---|
| Disc images | CCI (single files and split sets), XISO and raw images; XDVDFS; XBE executables |
| CPU: x86-64 translator | working; the backend on x86-64 Linux. A device register an instruction keeps using is reached without a host fault after its first access |
| CPU: KVM backend | working; a developer option (`XBEMU_CPU=kvm`). Its savestates do not load on the translator |
| CPU: interpreter | working; the backend of hosts without the other two (macOS on Apple silicon), where hot blocks are compiled to AArch64 code. Slower than the other backends: a title's heavier scenes do not reach full speed |
| Kernel (HLE) | 219 exports implemented, 36 stand-ins, 82 unimplemented, which stop the guest with a clear message (`docs/hw/kernel-exports.md`) |
| GPU | the vendored C renderer on Vulkan, behind a Rust register front end; render scale up to 4x. On macOS through MoltenVK, which lacks point-mode polygons, sampler LOD bias and wide lines |
| Audio | the vendored C APU, 48 kHz stereo output |
| App | forge-app's, as in every emuforge emulator: window, menu, keys, gamepads, sound, slots and screenshots (`apps/xbemu/README.md`). Pictures are shared with its OpenGL without a copy where both are on one GPU and driver, and go through memory otherwise |
| Input | up to four gamepads through `gilrs`, with pressure for the analog buttons and both rumble motors; the keyboard plays port 1. The mapping is changed on the menu's Controls page |
| Menu | Guide button, F1 or Escape; stops the title; settings are saved |
| Programs and front ends | forge-app's `--control` (a Unix socket for scripts, beside the window and the menu) and `--core` (a front end loads titles and controls them on standard input and output, with no menu). The calls xbemu answers and those it refuses are in `apps/xbemu/README.md` |
| Savestates | ten slots a title, with pictures; the hard disk files they need are kept once beside them. A title can start from one (`--state`). The old app's settings and slots are read into forge-app's files once (`apps/xbemu/src/migrate.rs`) |
| Restarts | a title restarts into another of its executables, or its own, in the same process (`XLaunchNewImage`), with its launch data, the memory it keeps and what else it left in RAM |
| Disc speed | console speed or fast loading, switchable while a title runs. A read that goes to a drive makes its thread wait at either speed: fast loading leaves out the transfer's time |
| Compatibility lab | titles run without a window, a whole collection unattended or one driven live, and made into published results (`apps/xbemu-lab/README.md`). Replaying a recorded route is experimental. Live sessions need a Unix host |
| Host power | on Linux the host's power profiles service is asked to hold its performance profile while a title runs, and given it back at exit; the menu's Performance profile (`host_performance = 0` in `settings.txt`) leaves the host as it is set |

## Titles

[emuforge.org](https://emuforge.org/emulators/xbemu/compatibility/) has each
title's newest result, with pictures, and
[what stops titles](https://emuforge.org/emulators/xbemu/compatibility/problems/).
These results are automatic: they say that a title shows a picture and keeps
running, and not how well it plays. Titles that people have watched:

| Title | State |
|---|---|
| Halo: Combat Evolved | in game at full speed |
| Fuzion Frenzy | in game, close to full speed |
| Tiger Woods PGA Tour 2004 | in game at full speed |
| Morrowind | works, with its restart and savestates |
| Test Drive | works, with its restart and rumble |
| Pure Pinball | works |
| FIFA Soccer 2005 | matches run fine; the menus' graphics are drawn, seen in pictures only |
| Dr. Muto, NHL 2K6, NHL 2K7, Tiger Woods PGA Tour 06 and 07, X2: Wolverine's Revenge | run fine |

Known problems with titles:

| Title | Problem |
|---|---|
| The Hobbit | crashes at times, about 20 seconds in. The crash is in its USB library, as it sends many rumble commands at once |
| ESPN NFL Football | at times it stops drawing new frames in its first 30 seconds, most often in its opening videos. The first build that was swept (8c12a73) does it too |
| Phantasy Star Online Episode I & II | skipped for now, as it is of little use without Xbox Live. After its title screen it starts the dashboard's updater, which crashes. No dashboard is installed |
| NBA Live 07 | always loads at the console's disc speed. With fast loading it runs out of its own memory and stops |
| Crash Tag Team Racing | is always told that the console's widescreen setting is off: its own 16:9 mode cuts off the top and the bottom of the picture, its button prompts too |

## Limitations

- Pad input is read while the window is unfocused.
- Widescreen applies when the console is turned on again (the menu's Reset
  game); the other settings apply while a title runs.
- A title that does nothing but restart is ended: after eight restarts in a
  row that each come within three seconds and without a picture, the next one
  ends the session. One that shows pictures is left to go on.
- Titles boot one after another in one process, and the menu's Reset boots the
  disc again in it. A disc that needs another amount of RAM than the first one
  booted in the process (a debug kit's 128 MiB after a retail title's 64, or
  the other way round), or another GPU device, needs a new process: the
  renderer is made once in a process. When a title restarts into another of
  its executables, the amount of RAM stays the first executable's.
- A title that changes the processor's own tables (its page directory or its
  interrupt table) has no savestates, as they do not hold the tables: Fable,
  Fable: The Lost Chapters, Hitman 2 and Xbox Music Mixer. With the translator
  and the interpreter, a page fault handler of its own runs, but not one that
  it has for another vector, and its view of the tables at `0xC0000000` is
  empty. The interpreter is slow for both Fables without its code generator,
  which has not been run with these titles.
- Xbox Music Mixer has code to run in ring 3. With KVM a thread's ring is not
  kept when another thread runs, and choosing a song ends the session there
  (a triple fault). The translator and the interpreter stop the title there.
  Its menus do not go there.
- A savestate holds the title's cache partitions but not its saved games
  nor the console's stored settings. It names the executable it is of, which is
  booted first when another one runs; all of a disc's are kept under the title
  that the disc boots into. A state from a build that laid the
  console's memory out differently is refused with a message.
- The guest RAM import into Vulkan is used on Intel integrated GPUs only;
  other GPUs take a copy.
- Audio devices that are not 48 kHz stereo are untested, as is X11 (Wayland
  is what is used day to day).

## Not supported yet

- Platforms other than Linux x86-64, macOS (Apple silicon), and Android arm64 (`ROADMAP.md`). Intel macOS is deferred until it has a fast CPU backend.
- A library with the C API, libretro (below), and WebAssembly (live core with
  vendored C Vulkan renderer, threads and native x86-64/KVM CPU backends).
  `--core` keeps the picture and the sound in the program's own window and sound
  device: a front end cannot take them yet.
- Memory by name for tools (`read_memory` and `write_memory` on the control
  channel).
- On macOS: the GameController framework for full gamepad input (some, such as
  an Xbox pad on USB, cannot be read by `gilrs` alone) and Core Haptics for
  their rumble. (forge-app already uses GameController to claim the gamepad's
  home button for the menu, and opens a native file picker when started without
  a disc.)
- A choice of GPU in the menu. `XBASED_GPU` (`development.md`) chooses one.
- CHD and extracted-folder images.
- Networking, memory units, the Communicator headset.

### Why xbemu is not a libretro core yet

libretro's interface steps a core: the front end calls `retro_run`, the core
runs one frame and returns, and it hands over that frame as plain pixels or
draws it into an OpenGL or Vulkan context that the front end gives it. xbemu
does not work that way. The Xbox runs by itself, on threads of its own (the
guest CPU, the GPU's vertical blank, the APU) at the console's own pace, and its
renderer draws with a Vulkan instance and device of its own, which the C
renderer makes itself. A frame cannot be asked for, and the picture is on a GPU
that libretro did not give it. forge's libretro adapter therefore refuses a
console that runs by itself, and the C API does too. To become a libretro core,
xbemu needs: its renderer to draw with the Vulkan device that libretro's front
end gives, and hand it each image; a way to give libretro the newest frame at
each `retro_run`, or "the same as before", with the sound setting the pace and
no thread of the front end's held; and forge's adapter to take a live core in
that way. Rewind, run-ahead and netplay would still not be offered, as the
console does not give the same output for the same input.

## Extras

Cheats, mods, HD textures, uncapped frame rates, shaders, CRT filters and FSR
upscaling are
[extras](https://github.com/emuforge/harness/blob/main/guides/commandments.md#extras):
optional crates that plug in, and are not part of the core. xbemu has no plug
points for them yet, and there are no extras yet.

## Commandments not kept yet

[What every emuforge core has to have](https://github.com/emuforge/harness/blob/main/guides/commandments.md),
and what is missing here. The order of work is in `ROADMAP.md`. These are the gaps
that are known: the rest of the list has not been checked point by point.

| | Missing |
|---|---|
| 1. The interface | `xb-core` has an interface of its own, in Rust only. emuforge's is a draft |
| 2. One binary | the published binary is standalone and `--core`, and cannot be loaded as a library. Its entry point and packaging are its own, as forge has no standard wrapping yet. It is built with `panic = "abort"`, and a library has to unwind |
| 3. Steps aside | `--core` has the menu off and the front end in charge of the settings, but keeps its own window and sound. There is no library mode (the C API) and no libretro |
| 5. The base and settings | the base is xbemu's own features. Its settings are a list of data in the app (`apps/xbemu/src/main.rs`), not in the core, so another front end cannot read them. Widescreen applies when the console is turned on again |
| 6. Loading again | a disc that needs another amount of RAM than the first one booted in the process, or another GPU device, needs a new process |
| 7. Never the game | fast loading keeps the console's timing for a few known titles |
| 8. A standard build and speed | there is no automatic standard for speed. `dsp-recompiler` is a Cargo feature, `cargo release-build` and a plain release build differ in link-time optimization, and environment variables (such as `XBEMU_WAIT_LOOPS` and `XBEMU_FRAME_HOLD`) change how it runs. `development.md` lists them, with the debug switches of the vendored C, which have not been checked one by one |
| 9. Tested in every mode | CI does not run the program: `--core` and `--control` were tested by hand on a hidden screen, as no workflow has a disc |
| 10. Rust | the renderer and the APU are vendored C |

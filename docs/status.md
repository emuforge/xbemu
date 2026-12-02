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
| CPU: KVM backend | working; used when the host has `/dev/kvm` |
| CPU: x86-64 translator | working; always available, less tested than KVM |
| CPU: interpreter | working; the backend of hosts without the other two (macOS on Apple silicon), where hot blocks are compiled to AArch64 code. Slower than the other backends: a title's heavier scenes do not reach full speed |
| Kernel (HLE) | 219 exports implemented, 36 stand-ins, 82 unimplemented, which stop the guest with a clear message (`docs/hw/kernel-exports.md`) |
| GPU | the vendored C renderer on Vulkan, behind a Rust register front end; render scale up to 4x. On macOS through MoltenVK, which lacks point-mode polygons, sampler LOD bias and wide lines |
| Audio | the vendored C APU, 48 kHz stereo output |
| App | forge-app's, as in every emuforge emulator: window, menu, keys, gamepads, sound, slots and screenshots (`apps/xbemu/README.md`). Pictures are shared with its OpenGL without a copy where both are on one GPU and driver, and go through memory otherwise |
| Input | up to four gamepads through `gilrs`, with pressure for the analog buttons and both rumble motors; the keyboard plays port 1. The mapping is changed on the menu's Controls page |
| Menu | Guide button, F1 or Escape; stops the title; settings are saved |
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

## Limitations

- Pad input is read while the window is unfocused.
- Widescreen and the CPU backend apply when the console is turned on again
  (the menu's Reset game); the other settings apply while a title runs.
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
  kept when another thread runs. The translator and the interpreter stop the
  title there. Its menus do not go there.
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

- Platforms other than Linux x86-64 (`ROADMAP.md`).
- Modes other than standalone: `--core`, a library with the C API, and
  libretro (see below).
- On macOS: the GameController framework for gamepads (some, such as an Xbox
  pad on USB, cannot be read otherwise), Core Haptics for their rumble, and an
  Open panel when the app is started without a disc. The app before forge-app
  had them; forge-app does not have them yet.
- A choice of GPU in the menu. `XBASED_GPU` (`development.md`) chooses one.
- CHD and extracted-folder images.
- Networking, memory units, the Communicator headset.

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
| 2. One binary | the published binary has only standalone mode, and cannot be loaded as a library. Its entry point and packaging are its own, as forge has no standard wrapping yet. It is built with `panic = "abort"`, and a library has to unwind |
| 3. Steps aside | there is no mode with the menu off and a front end in charge |
| 5. The base and settings | the base is xbemu's own features. Its settings are a list of data in the app (`apps/xbemu/src/main.rs`), not in the core, so another front end cannot read them. Widescreen applies when the console is turned on again |
| 6. Loading again | a disc that needs another amount of RAM than the first one booted in the process, or another GPU device, needs a new process |
| 7. Never the game | fast loading keeps the console's timing for a few known titles |
| 8. A standard build and speed | there is no automatic standard for speed. `dsp-recompiler` is a Cargo feature, `cargo release-build` and a plain release build differ in link-time optimization, and environment variables (such as `XBEMU_WAIT_LOOPS` and `XBEMU_FRAME_HOLD`) change how it runs. `development.md` lists them, with the debug switches of the vendored C, which have not been checked one by one |
| 9. Tested in every mode | there is only one mode to test |
| 10. Rust | the renderer and the APU are vendored C |

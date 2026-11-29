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
| Input | up to four gamepads; the keyboard plays port 1. On macOS pads are read through Apple's GameController framework; an Xbox pad rumbles over Bluetooth but not on USB, where macOS does not pass rumble on |
| In-game menu | Guide button, F1 or Escape; pauses the title; settings are saved |
| Savestates | ten slots a title, with pictures; a title can start from one (`--state`) |
| Disc speed | console speed or fast loading, switchable while a title runs |
| Compatibility lab | titles run without a window, a whole collection unattended or one driven live, and made into published results (`apps/xbemu-lab/README.md`). Replaying a recorded route is experimental. Live sessions need a Unix host |
| Host power | on Linux the host's power profiles service is asked to hold its performance profile while a title runs, and given it back at exit; `host_performance = false` in `settings.txt` leaves the host as it is set |

## Titles

[emuforge.org](https://emuforge.org/emulators/xbemu/compatibility/) has each
title's newest result, with pictures, and
[what stops titles](https://emuforge.org/emulators/xbemu/compatibility/problems/),
most of all that a title relaunches. These results are automatic: they say that
a title shows a picture and keeps running, and not how well it plays. Titles
that people have watched:

| Title | State |
|---|---|
| Halo: Combat Evolved | in game at full speed |
| Fuzion Frenzy | in game, close to full speed |
| Tiger Woods PGA Tour 2004 | in game at full speed |

## Limitations

- Pad input is read while the window is unfocused.
- Widescreen and the CPU backend apply at the next boot; the other settings
  apply while a title runs.
- A title that relaunches, into another executable or its own, ends the
  session.
- One title a process: the renderer and the APU cannot be torn down and
  started again.
- `--frames` and `--screenshot-at` count window refreshes, not the title's
  frames.
- A savestate holds the title's cache partitions but not its saved games
  nor the console's stored settings. A state from a build that laid the
  console's memory out differently is refused with a message.
- The guest RAM import into Vulkan is used on Intel integrated GPUs only;
  other GPUs take a copy.
- Audio devices that are not 48 kHz stereo are untested, as is X11 (Wayland
  is what is used day to day).

## Not supported yet

- Platforms other than Linux x86-64 (`ROADMAP.md`).
- A libretro core.
- CHD and extracted-folder images.
- Networking, memory units, the Communicator headset.
- Cheats, mods, uncapped frame rates, CRT filters and FSR upscaling.

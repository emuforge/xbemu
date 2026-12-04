# Attribution

xbemu is licensed under the GNU General Public License, version 3 or (at your
option) any later version. See `COPYING`.

## Lineage

| Project | Relationship | License |
|---|---|---|
| [xemu](https://github.com/xemu-project/xemu) | QEMU-based original Xbox emulator | GPL-2.0-or-later |
| [hakuX](https://github.com/rfandango/hakuX) | fork of xemu for Android | GPL-3.0-or-later |
| [xbased](https://github.com/crazyriddler/xbased) | started from hakuX; the reference this core was written from | GPL-3.0-or-later |

xbemu is a derived work of xbased. The Rust code in `crates/` and `apps/`
was written from xbased 1.2.5, with fixes of its releases up to 1.2.30
ported since: much of the kernel, the devices, the disc formats and the
memory model follow its design, and it remains the reference the core is
checked against. Some of the later fixes were written in xbemu's own way,
such as the kernel pool's chunks at addresses of their own (from 1.2.17's
idea that the pool's memory moves out of a large block's way). The vendored
renderer and audio processor are xbased 1.2.12's files; the renderer has the
fixes of later releases up to 1.2.30 that its `PATCHES.md` lists, each taken
on its own (each directory's README names the commit). That is why xbemu is, and has to be,
GPL-3.0-or-later. The aim is a core in pure Rust; the vendored code below is
what has not been rewritten yet.

**Two parts were not from xbased:** the menu that xbemu had before its app
moved to forge-app (`crates/xb-menu`, whose font is in the public domain), and
how a savestate is encoded. They were written for xbemu. What a savestate has,
and in which order, does follow xbased. [forge](https://github.com/emuforge/forge)
has its own versions of both parts, under the MPL-2.0, and the app's menu is now
forge's (below).

Thanks to the authors of xbased, hakuX and xemu, and of the projects xemu
itself builds on (QEMU, and Hatari for the DSP56300 emulator).

## Notices kept in Rust files

`crates/xb-devices/src/nic.rs` follows the register model of xemu's nvnet
device (LGPL-2.1-or-later; Copyright (c) 2013 espes, Copyright (c) 2015-2025
Matt Borgerson). The notice is in the file.

## Vendored code

| Path | From | License |
|---|---|---|
| `vendor/xbased-hle` | xbased `hw/xbox/hle` (the GPU renderer, from hakuX) | GPL-3.0-or-later |
| `vendor/xbased-hle` (parts) | `stb_image_write.h` (public domain / MIT), the FSR1 shader text (MIT) | see the directory's README |
| `vendor/xbased-apu` | xbased `native/dev/apu` (from xemu; DSP56300 emulator from Hatari) | LGPL-2.1-or-later, GPL-2.0-or-later, BSD-3-Clause; see the directory's README |
| `vendor/xbased-apu/third_party/zydis` | Zydis and Zycore (the encoder the DSP recompiler emits code with) | MIT |

Each vendored directory has a `README.md` naming its source revision and a
`PATCHES.md` listing local changes.

## Libraries

Third-party libraries fetched at build time by `tools/fetch-deps.sh` and Rust
crates from crates.io keep their own licenses; all are GPLv3-compatible.

The app is [forge](https://github.com/emuforge/forge)'s `forge-app`, MPL-2.0: the window,
the menu (its font is from `font8x8` by Daniel Hepper, in the public domain), sound, gamepads
and savestate slots. On Linux its sound uses `forge-pulse`, whose messages the `pulseaudio`
crate by Colin Marc, MIT, makes and reads: <https://github.com/colinmarc/pulseaudio-rs>. The
gamepad mappings that `gilrs` has are from the SDL game controller database.

This software is based in part on the work of the Independent JPEG Group (through the
`jpeg-encoder` crate, which writes screenshots and the lab's pictures).

## Shipped beside the binary

| What | Where | License |
|---|---|---|
| [MoltenVK](https://github.com/KhronosGroup/MoltenVK) (Vulkan on Metal), Homebrew's build | `xbemu.app/Contents/Frameworks` in the macOS app, its license in `Contents/Resources/licenses` | Apache-2.0 |

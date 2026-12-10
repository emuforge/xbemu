# Development

How to build, run and debug xbemu. Linux x86-64 is the primary host; macOS on
Apple silicon also builds and runs locally.

## Building

Needed on the host: the Rust toolchain named in `rust-toolchain.toml`,
`clang` and `clang++`, `cmake`, `ninja` or `make`, `python3`, a C++ standard
library, the development packages the window, audio and gamepad crates link
against (`docker/Dockerfile` has the list for Debian), and at run time a
Vulkan loader with a Vulkan 1.1+ driver.

```
tools/fetch-deps.sh                 # once: the renderer's third-party sources into third_party/
cargo build --release -p xbemu
./xbemu path/to/game.cci            # builds if needed, then runs
```

`tools/docker-build.sh` makes the release build inside the image in
`docker/`: the one CI publishes, linked against an old glibc so it runs on
any current distribution, and packaged as a tarball and an AppImage
(`docs/releasing.md`). It needs Docker or Podman and nothing else.

The vendored C (the renderer and the APU) is compiled `-O3` in every
profile; the Rust profiles are in the root `Cargo.toml`. Use `--release`
for anything about speed.

## Running

The app is forge-app's (`apps/xbemu/README.md`), and so is its command line:

```
xbemu <disc image> [--data-dir DIR] [--fullscreen] [--volume N] [--log LEVEL]
      [--cpu auto|kvm|translator] [--state STATE] [--frames N]
      [--screenshot-at N] [--screenshot-dir DIR] [--control[=PATH]]
xbemu --core [--data-dir DIR] [--log LEVEL] [--cpu ...]
```

- F1, Escape or a gamepad's Guide button opens and closes the menu. F11,
  Alt+Enter and a double click switch fullscreen, and F12 saves a screenshot
  (JPEG) into `--screenshot-dir`, by default `screenshots/` in the data
  directory.
- F2 saves a state to the current slot and F4 loads it; F6 and F7 choose
  the slot (0 to 9). The menu's "Save states" page lists the slots with the
  picture each was saved at. `--state N` or `--state FILE` starts the title
  from a savestate instead of from its boot.
- `--cpu` chooses the CPU backend for one run; the menu's "CPU backend" is
  the saved choice. Auto takes KVM when `/dev/kvm` is usable and logs why
  not otherwise.
- `--frames N` ends the run after N pictures of the title, and
  `--screenshot-at N` saves a picture after the Nth. For automated runs:
  `--frames` with a data folder of its own, and forge's `tools/drive.py` to
  press keys on a hidden screen.
- Exit status: 0 a normal end, 1 the title did not boot, 2 a usage error,
  3 the title stopped with an error or ended by itself.

### The data directory

`$XDG_DATA_HOME/xbemu` or `~/.local/share/xbemu`, or `--data-dir`:

| Path | What |
|---|---|
| `settings.txt`, `controls.txt` | forge-app's settings and controls, `name = value` lines; written when the menu changes one. `host_performance` (the menu's Performance profile, on by default) asks the host's power profiles service for its performance profile while a title runs: set it to `0` when measuring how a title runs under the host's own power settings. An old app's `settings.txt` is read once, and kept as `settings.before-forge-app.txt` |
| `eeprom.bin` | the console's EEPROM, made at the first boot |
| `hdd/PartitionN/` | the hard disk's partitions 1 and 2 as host folders (saves under `Partition1/UDATA/<title id>`) |
| `hdd/cache/<title id>/` | that title's cache partitions (`Partition3` to `Partition5`) and what is kept of their raw sectors |
| `cache/` | the renderer's pipeline and shader caches, per title |
| `screenshots/` | F12's pictures |
| `states/<game id>/` | forge-app's savestate slots: `slotN.state`, the picture `slotN.bmp`, and `slotN.needs`, the list of files in `files/` the slot needs |
| `states/<game id>/files/` | the cache partitions' files as the slots were saved with them, each once, named by its hash; a file no slot lists is removed at the next save |
| `states/<title id>/` | the old app's slots, which are read into the new folder once and left as they are |

Deleting the directory gives a factory-new console. Automated runs should
use their own (`--data-dir target/test-data`).

## Environment variables and test hooks

| Variable | Read by | Effect |
|---|---|---|
| `XBEMU_SCRIPT` | `xb-core` | a scripted session, below |
| `XBEMU_CPU` | `xb-core` | `kvm`: the guest runs under KVM instead of the translator, on Linux x86-64 (to compare; its savestates do not load on the translator, nor the translator's on it). `translator`: the translator, which is the default there |
| `XBEMU_WAIT_LOOPS` | `xb-core` | `off`: the title's wait loops run as guest code instead of being waited out on the host (to compare) |
| `XBEMU_CENSUS` | `xb-cpu-kvm`, `xb-kernel` | `1`: INFO lines starting `census:`. Under `cpu`, each second: how often and why the guest left `KVM_RUN`, and for how long. Under `kernel`: about 1,000 samples a second at uneven times, each saying whether `spin.rs` proves a wait there and, if not, the first thing that stopped the proof and its address. A reason is only the first obstacle, and a sample with one may be real work. Then the kernel's own looks: how many, their time, and whether the last proof held, a new one was made or why none (the six most frequent, with addresses). For a proof that holds until a clock reading, each sample also checks that the thread did not leave the loop before then: a line `clock proofs N ... kept K broken B` each second, and a line for each broken one. It changes nothing else; off by default |
| `XBEMU_WAIT_CLOCK` | `xb-kernel` | `off`: a wait loop that reads the clock (`KeQueryPerformanceCounter` or `RDTSC`) and is proven to change nothing until a reading is no longer waited out on the host until then (to compare); such proofs are still made and, with the census, checked |
| `XBEMU_FRAME_HOLD` | `xb-core` | `on` or `off`: the frame-latency hold always or never taken, instead of judged (to compare) |
| `XBEMU_GPU_RAM_COPY` | the renderer | guest RAM copied to the GPU as on a discrete one, not imported (to compare) |
| `XBEMU_TITLES_DIR` | tests | the titles stash, instead of `titles/` (below) |
| `XBEMU_TEST_LOG`, `XBEMU_TEST_SECONDS`, `XBEMU_TEST_HDD` | `xb-kernel`'s `tests/title_boot.rs` | its log level, time limit and a hard disk to start from |
| `XBEMU_DEPS_DIR` | `xb-gpu`'s build | where the third-party sources are, instead of `third_party/` |
| `XBASED_HLE_*`, `XBASED_GPU`, `DEBUG_XBASED_*` | the renderer | the vendored renderer's debug switches (`crates/xb-gpu/README.md`) |
| `NC_APU_*`, `XBASED_DSP_REC`, `XBASED_APU_STATS` | the APU | the vendored APU's (`crates/xb-apu/README.md`) |

### `XBEMU_SCRIPT`

A list of `milliseconds:action` steps separated by commas; the time counts
from the first `Core::step` (about when the window opens). The script is the
process's first boot's: a title booted after it in the same process (the
menu's Reset game) runs without one.

| Action | Effect |
|---|---|
| `a` `b` `x` `y` `black` `white` `lt` `rt` `start` `back` `up` `down` `left` `right` `lthumb` `rthumb` | the button held on port 1 for 120 ms |
| `plug=N` `unplug=N` | a controller plugged into port N (1 to 4), or pulled |

Presses are added to what the app gives for port 1. The menu, screenshots,
savestates and the end of a run are the app's: its keys, `--frames`,
`--screenshot-at` and `--state`. An example for Halo (the title's own menu is
up about 20 seconds after boot), into the campaign with a picture after 1,500
of its pictures:

```
XBEMU_SCRIPT='21000:a,23500:a,26500:a,29500:a,32500:a' \
  target/release/xbemu game.cci --data-dir /tmp/xbemu-data --screenshot-at 1500 --frames 2000
```

## Reading a session's log

`--log info` (the default) has what a player may need: the title and its CPU
backend, controllers, saved states and pictures, why the title ended, and
what failed.

`--log debug`, which the lab records, tells the story: the disc, the CPU
backend and why, the kernel's stage lines (`stage S0 xbe loaded`, `S1 entry`,
`S2 first kernel call`), file opens (`fs: open ...`), failed calls (`ktrace:
...`), the renderer's lines (`gpu: hle-...`), USB enumeration (`usb: hub:
address 1`, `gamepad: address 2`), and every five seconds the machine's
statistics:

```
core: per s: 30.0 flips, 30.0 presents, 698 traps, 2064 cpu exits, 2209 mmio, 33 page faults
  (3 first writes, 30 stale, 0 the title's), 48011 audio frames, 5 APU interrupt acks, 0 mailbox waits,
  61 USB register reads | holds 0 (...) | guest CPU thread 100% of a host core | irq pending 0000,
  guest time 25.0 s
```

- *flips*: frames the title showed. *presents*: pictures the app took of
  them.
- *traps*: kernel calls plus the kernel's return sentinels. *cpu exits*:
  every return of `Cpu::run` (traps, kicks, halts).
- *mmio*: device register accesses. *page faults*: guest faults handed to
  the machine; *first writes* and *stale* are write tracking's (the tracker
  also counts first writes the kernel makes on the guest's behalf, so that
  figure can exceed the faults); *the title's* were raised as its own
  exceptions.
- *audio frames* must stay at 48,000 while the title runs. *APU interrupt
  acks* are the title's handler clearing causes; *mailbox waits* the
  DirectSound fixup's calls.
- *holds*: waits of the guest CPU for the renderer, and the time kept out of
  guest time. *irq pending*: lines asserted at that moment (bit n: IRQ n).

It also has each crate's mechanism and the first 400 register accesses.
`--log trace` adds every kernel call. A fatal guest condition prints the
kernel's report (reason, registers, recent calls, every thread) at ERROR.

## The reference

xbased 1.2.5 boots the same games and logs the same events, so a stall or a
difference is found by comparing logs, not by guessing. It is not in this
repository; build it from its own source with its diagnostics on. It opens a
window and uses its own data folder, so keep runs short. How its lines map
to ours:

| Reference | xbemu |
|---|---|
| `xbased-native-frontier: stage S0/S1`, `xbased-ktrace:` | `kernel: stage ...`, `kernel: ktrace: ...` |
| `xbased-native-io: open ...` | `fs: open ...` |
| `xbased-native-mmio: nv2a r+000000 -> ... (4)` (first 400) | `core: mmio: nv2a r+000000 -> ... (4)` at DEBUG |
| `xbased-native-usb:` | `usb:` |
| `xbased-apu:` | `apu:` |
| `xbased-hle-*:` | `gpu: hle-*:` |
| `xbased-native-stats: per s: kcalls N ... mmio N` | `core: per s: ... traps ... mmio` |
| `xbased-hle-fps: 30.0 fps` | `gpu: hle-fps: 30.0 fps` |

## Tests and the titles stash

```
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Before a commit, `tools/check.sh` runs everything CI checks, in its order:
those three (formatting as `--check`), `cargo deny check` and
`forge-docs check .`. With names, it runs only those parts, as CI does:
`tools/check.sh format clippy`. The rustdoc is not checked. A doc link
to an item that exists on one platform only, such as a `cfg(target_os =
"macos")` module, is broken on the others: name it
in plain code (`` `macos` ``) rather than as a link. Most tests
need nothing but the toolchain. Some need more and say so in a printed note
when they pass without checking anything:

- **A real title.** No game data is in the repository. Link your own images
  into `titles/` under the keys `titles/README.md` lists
  (`ln -s /path/to/image.cci titles/halo-ce.cci`) and the same `cargo test`
  boots them: `xb-kernel`'s `tests/title_boot.rs`, and `xb-core`'s
  `tests/title_session.rs` and `tests/title_draws.rs`, which also need a
  Vulkan device. None opens a window.
- **KVM.** The KVM backend's tests and the cross-checks between the two CPU
  backends need a usable `/dev/kvm`.
- **Vulkan.** The renderer's headless tests need a Vulkan 1.1 device.

CI has no game data and no GPU, so a change to what those tests cover has
to be run locally before it is done.

## The compatibility lab

`xbemu-lab` runs titles without a window: a whole collection unattended, or
one title driven live by an agent or a person
([its guide](https://github.com/emuforge/xbemu/tree/main/apps/xbemu-lab)).
Use it to find the causes that stop the most titles and to check a fix
against them. What it keeps is in `local/lab`, which git ignores and which is
never published.

Its results go to the
[xbemu-compatibility](https://github.com/emuforge/xbemu-compatibility)
repository, a submodule at `compatibility/`. Nothing in the build needs it:

```
git submodule update --init compatibility            # the commit recorded here
git submodule update --init --remote compatibility   # the latest of its main
```

Git records one commit of a submodule. `branch = main` in `.gitmodules` is
what `--remote` follows; the recorded commit changes only when a commit here
changes it, which no result needs.

## The Android app

The app is a library (`apps/xbemu/src/lib.rs`), which forge's activity runs on Android, and which a front end with several cores links (`CORE`, without the `activity` feature). Every pre-release has the APK (`xbemu-<commit>-arm64-android.apk`), signed with emuforge's key for apps installed by hand. To build it, with the Android SDK, its NDK, the `aarch64-linux-android` target and `cargo-ndk`:

```sh
../forge/tools/android-apk.sh xbemu org.emuforge.xbemu xbemu target/android/xbemu.apk
adb install -r target/android/xbemu.apk
```

Started from its icon, it asks for a game with the system's file picker, and reads only that file. `adb shell am start -n org.emuforge.xbemu/org.emuforge.app.ForgeActivity --esa args '<game>,--log,debug'` starts it with a game in its own folder on the phone (`/sdcard/Android/data/org.emuforge.xbemu/files`, where `log.txt` is too). The icon is `packaging/android`, which `../forge/tools/android-icon.sh assets/logo/xbemu-icon.svg` makes from the logo.

It needs the third-party sources first (`tools/fetch-deps.sh`). Android lets an app read a picked file only through the picker, so xbemu opens its disc images as forge-app opens games (`xb_formats::block::set_opener` with forge-disc's `opened::open`). A split CCI opens from the picker only as one part: the parts beside it are not the app's to read.

## The documentation

<https://emuforge.org/emulators/xbemu/docs/> is this `docs/` folder. Only
the Markdown is here: emuforge.org makes the pages, hourly. A new page is
added to `docs/SUMMARY.md`. A page starts with its one `#` heading and has no
HTML, and its links to other files are relative. To check them:

```
cargo install --locked --git https://github.com/emuforge/forge forge-docs   # once
forge-docs check .
```

### The developer reference

The rustdoc of every crate in the workspace, private items included, is not
published. To build it:

```
cargo doc --workspace --no-deps --document-private-items --locked
```

It is in `target/doc`, and `xb_core/index.html` there is the way in: it is
the one API a front end uses. Each crate's `README.md` in the repository says
what the crate owns and its invariants.

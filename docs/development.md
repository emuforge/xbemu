# Development

How to build, test, debug, and contribute to xbemu. Player usage, controls, and menu settings are
in [Using xbemu](using.md); release packaging and CI workflows are in [Releasing](releasing.md).

## Building from source

Prerequisites:

- The Rust toolchain pinned in `rust-toolchain.toml` (pure Rust workspace; no C/C++ compiler or
  CMake is required beyond a standard system linker).
- On Linux, `forge-app` links ALSA and udev development libraries (`libasound2-dev` and
  `libudev-dev` on Debian/Ubuntu; `alsa-lib-devel` and `systemd-devel` on Fedora/RHEL;
  `alsa-lib-dev` and `eudev-dev` on Alpine).
- At run time, a Vulkan loader (`libvulkan.so.1`, `vulkan-1.dll`, or bundled MoltenVK on macOS)
  and a Vulkan 1.1+ driver.

```sh
cargo build --release -p xbemu
./xbemu path/to/game.cci                    # builds if needed, then launches
cargo build --release -p xbemu-core         # dynamic forge-c library (cdylib)
cargo build --release -p xbemu-lab          # headless compatibility lab
```

Always use `--release` when measuring speed or running real titles. Cargo profiles live in the
root `Cargo.toml`.

### Containerized Linux and cross-platform builds

With a sibling `forge` checkout (`../forge`):

- **Linux glibc / musl (Docker or Podman):**
  ```sh
  ../forge/release/build-linux.sh .
  LIBC=musl ../forge/release/build-linux.sh .
  ```
- **macOS (Apple silicon, native):**
  ```sh
  ARCHS=arm64 MOLTENVK=brew ../forge/release/build-macos.sh .
  ```
- **Android (arm64, with Android SDK/NDK, `aarch64-linux-android` target, and `cargo-ndk`):**
  ```sh
  ../forge/tools/android-apk.sh xbemu org.emuforge.xbemu xbemu target/android/xbemu.apk
  adb install -r target/android/xbemu.apk
  ```
  To launch on a device with explicit arguments and a disc placed in app storage
  (`/sdcard/Android/data/org.emuforge.xbemu/files`, where `log.txt` is also written):
  ```sh
  adb shell am start -n org.emuforge.xbemu/org.emuforge.app.ForgeActivity \
    --esa args '<game>,--log,debug'
  ```

See [Releasing](releasing.md) for the full artifact matrix and verification scripts.

## Pre-commit checks (`tools/check.sh`)

Before every commit, run `tools/check.sh`. It runs the exact checks CI runs, in order:

```sh
./tools/check.sh                     # format, clippy, tests, bins, licenses, markdown
./tools/check.sh format clippy       # subset of checks
```

The six parts are:

1. `format`: `cargo fmt --all --check`
2. `clippy`: `cargo clippy --workspace --all-targets --locked -- -D warnings`
3. `tests`: `cargo test --workspace --locked` and `python3 -B -m unittest discover -q -s tools`
4. `bins`: builds the workspace and verifies `--version` / `--help` on `xbemu` and `help` / `--help` on `xbemu-lab`
5. `licenses`: `cargo deny check`
6. `markdown`: `forge-docs check .` (install once with `cargo install --locked --git https://github.com/emuforge/forge forge-docs`)

When referencing platform-specific items in Rustdoc comments (such as a `cfg(target_os = "macos")`
module), write them as plain inline code rather than intra-doc links so builds on other platforms
stay warning-free.

## Test suites and the titles stash

Most unit and integration tests need only the Rust toolchain:

```sh
cargo test --workspace
cargo test -p xb-apu --no-default-features  # also test DSP interpreter without x86-64 JIT
```

Three categories of tests require extra host capabilities and print a skip note when absent (this
is what CI sees, since CI has no game files, no `/dev/kvm`, and no GPU):

- **Real titles (`titles/`):** Never place commercial game data in the repository. Symlink your own
  images into `titles/` using the keys in [titles/README.md](../titles/README.md) (or point
  `XBEMU_TITLES_DIR` at a folder). `xb-testkit` discovers them for:
  - `cargo test -p xb-kernel --test title_boot -- --nocapture` (headless kernel boot)
  - `cargo test -p xb-core --test title_session -- --nocapture` (full machine boot, render, pause/resume)
  - `cargo test -p xb-core --test title_reload -- --nocapture` (same-process multi-title reload and restart)
  - `cargo test -p xb-core --test title_draws -- --nocapture` (Vulkan rendering verification)
- **KVM differential oracle:** `xb-cpu-kvm`, `xb-kernel/tests/kvm.rs`, and the cross-backend
  agreement tests require a usable `/dev/kvm` on Linux x86-64. Every guest-code test runs across
  backends (`xb-cpu-kvm`, `xb-cpu-x64`, `xb-cpu-interp` interpreted and JIT-compiled) and asserts
  identical final registers, flags, and memory.
- **Headless Vulkan tests:** `xb-gpu/tests/headless.rs` and `xb-gpu/tests/shared.rs` require a
  Vulkan 1.1+ device.

Any change touching code covered by those tests must be run locally on a host with the matching
capability before committing.

## Diagnostic environment variables and scripted runs

Use `--data-dir target/test-data` for automated runs so your personal saves and settings stay
untouched. Environment variables can be passed directly or via `--env NAME=VALUE`:

| Variable | Read by | Effect |
|---|---|---|
| `XBEMU_CPU` | `xb-core` | Override backend for one run on Linux x86-64: `translator` (default) or `kvm` (developer oracle; savestates are not interchangeable with the translator) |
| `XBEMU_SCRIPT` | `xb-core` | Comma-separated `ms:action` input script for port 1 (`a`, `b`, `x`, `y`, `black`, `white`, `lt`, `rt`, `start`, `back`, `up`, `down`, `left`, `right`, `lthumb`, `rthumb`, `plug=N`, `unplug=N`); applies to the first boot of a process |
| `XBEMU_WAIT_LOOPS` | `xb-core` | `off`: disable host-side wait-loop sleeping and execute spin loops in guest code (for comparison) |
| `XBEMU_WAIT_CLOCK` | `xb-kernel` | `off`: disable host-side sleeping for clock-reading wait loops while still running proofs |
| `XBEMU_CENSUS` | `xb-cpu-kvm`, `xb-kernel` | `1`: emit per-second `census:` INFO summaries of KVM exits and wait-loop proof outcomes (`spin.rs`) |
| `XBEMU_FRAME_HOLD` | `xb-core` | `on` or `off`: force or disable the frame-latency hold (for comparison) |
| `XBEMU_GPU_RAM_COPY` | `xb-gpu` | Force host-staged RAM copies instead of `VK_EXT_external_memory_host` zero-copy import |
| `XBEMU_TITLES_DIR` | `xb-testkit` | Override `titles/` stash directory |
| `XBEMU_TEST_LOG`, `XBEMU_TEST_SECONDS`, `XBEMU_TEST_HDD` | `xb-kernel` (`title_boot`) | Log level, time limit, and starting HDD directory for kernel boot tests |
| `XBASED_GPU` | `xb-gpu` | Select the `N`th Vulkan physical device |
| `XBASED_HLE_CAPS`, `XBASED_HLE_QUIRKS`, `XBASED_HLE_GPL` | `xb-gpu` | Override detected Vulkan capabilities/quirks or disable GPL (`0`) |
| `XBASED_DSP_REC`, `XBASED_APU_STATS` | `xb-apu` | Toggle the DSP56300 x86-64 JIT (`0` disables) or enable APU statistics logging |

Example scripted run capturing a screenshot after 1,500 frames and exiting at 2,000 frames:

```sh
XBEMU_SCRIPT='21000:a,23500:a,26500:a' \
  target/release/xbemu game.cci --data-dir target/test-data \
  --screenshot-at 1500 --frames 2000
```

For end-to-end GUI testing on a hidden screen (menus, hotkeys, savestates, `--control`, `--core`),
use forge's `tools/drive.py` as described in the harness's `test-app` playbook.

## Reading logs

Log targets are short crate names: `disc`, `fs`, `cpu`, `mem`, `kernel`, `usb`, `dev`, `gpu`,
`apu`, `core`, `app`.

- `--log info` (default): player-facing events (booted title, CPU backend, controllers, savestates,
  screenshots, exit reason, fatal errors).
- `--log debug` (recorded by `xbemu-lab`): boot stages (`stage S0 xbe loaded`, `S1 entry`, `S2 first
  kernel call`), file opens (`fs: open ...`), failed kernel calls (`ktrace: ...`), renderer lines
  (`gpu: hle-...`), USB enumeration (`usb: hub: ...`, `gamepad: ...`), the first 400 MMIO accesses,
  and a 5-second machine statistics line:
  ```text
  core: per s: 30.0 flips, 30.0 presents, 698 traps, 2064 cpu exits, 2209 mmio, 33 page faults
    (3 first writes, 30 stale, 0 the title's), 48011 audio frames, 5 APU interrupt acks,
    0 mailbox waits, 61 USB register reads | holds 0 (...) | guest CPU thread 100% of a host core |
    irq pending 0000, guest time 25.0 s
  ```
  - *flips* / *presents*: title swaps vs frames consumed by the front end.
  - *traps* / *cpu exits*: kernel calls + return sentinels vs all `Cpu::run` exits.
  - *page faults*: split into write-tracking *first writes*, *stale* readback faults, and *the
    title's* own exceptions.
  - *audio frames*: should stay near 48,000/s while running; *mailbox waits* counts DirectSound
    GP-DSP fixup traps.
  - *holds*: time the guest CPU waited on the GPU and excluded from guest time.
- `--log trace`: logs every individual kernel call. Fatal guest conditions emit a full register,
  call-history, and thread dump at `ERROR`.

### Comparing against the reference (xbased)

When investigating a behavioral discrepancy, logs can be compared directly against xbased 1.2.5+
(built separately from its own source):

| Reference (xbased) | xbemu (`--log debug`) |
|---|---|
| `xbased-native-frontier: stage S0/S1`, `xbased-ktrace:` | `kernel: stage ...`, `kernel: ktrace: ...` |
| `xbased-native-io: open ...` | `fs: open ...` |
| `xbased-native-mmio: nv2a r+000000 -> ... (4)` | `core: mmio: nv2a r+000000 -> ... (4)` |
| `xbased-native-usb:` / `xbased-apu:` / `xbased-hle-*:` | `usb:` / `apu:` / `gpu: hle-*:` |
| `xbased-native-stats: per s: kcalls N ... mmio N` | `core: per s: ... traps ... mmio` |

## Profiling and A/B benchmarking

Two in-repo tools automate headless and live profiling (built on `../forge/tools/live_profile.py`):

- **`xbemu-lab profile`:** Headless timed capture with `--load NAME` or `--state FILE`, `--warmup`,
  `--seconds`, and `--hold BUTTONS`, printing JSON counters (`flips_per_s`, `guest_cpu_pct`,
  `cpu_ms_per_frame`) and Linux `/proc/self/task` per-thread CPU breakdowns without needing `perf`.
- **`tools/profile.py`:** Wraps `xbemu-lab profile`, `xbemu-lab serve`/`ask` + `perf` symbol
  reports (`run`, `report`), alternating multi-round A/B comparisons (`ab`), and live `attach` to
  a PID or `forge-app --control` Unix socket. Run its unit tests with:
  ```sh
  python3 -m unittest discover -s tools -p "test_*.py"
  ```

See [Performance](performance.md#measuring-and-profiling-locally) for the full checkpoint and A/B
workflow. Keep all game paths, checkpoint manifests, and raw captures in git-ignored `local/`.

## The compatibility lab (`xbemu-lab`)

`apps/xbemu-lab` runs titles headlessly without a window: either unattended across a collection or
driven live on Unix ([apps/xbemu-lab/README.md](../apps/xbemu-lab/README.md)). Working outputs live
under `local/lab/` (git-ignored, never published).

The standard fix loop is:

1. Run a sweep or targeted set in `xbemu-lab`.
2. Group failures by root cause (missing kernel export, I/O path edge case, page-table or thread
   scheduling bug, GPU barrier/format defect).
3. Fix the general hardware or kernel cause and add a unit or cross-backend test that fails without
   the fix.
4. Re-verify the affected titles and a sample of previously passing titles.
5. Publish packed results (`xbemu-lab pack`) via pull request to
   [xbemu-compatibility](https://github.com/emuforge/xbemu-compatibility).

`compatibility/` is an optional git submodule pointing at `xbemu-compatibility`; nothing in the
build requires it:

```sh
git submodule update --init compatibility
git submodule update --init --remote compatibility
```

## Contributing changes cleanly

Key repository rules (see [AGENTS.md](../AGENTS.md) for the complete list):

- **Respect crate layers:** L0 (`xb-types`, `xb-formats`, `xb-testkit`) -> L1 (`xb-cpu`, `xb-mem`,
  `xb-fs`) -> L2 (`xb-cpu-kvm`, `xb-cpu-x64`, `xb-cpu-interp`, `xb-kernel`, `xb-devices`, `xb-gpu`,
  `xb-apu`) -> L3 (`xb-core`) -> `apps/*`. Peer crates communicate through traits implemented by
  `xb-core`.
- **Keep `unsafe` contained:** Only `xb-mem`, `xb-cpu-kvm`, `xb-cpu-x64`, `xb-cpu-interp`
  (`src/jit/`), `xb-gpu`, `xb-apu`, and `xb-core` allow `unsafe`, with a `// SAFETY:` comment on
  every block. No vendored C or C++ code may be added.
- **Adding a kernel export:** Implement it in the relevant `xb-kernel` module (`ke`, `mm`, `ps`,
  `ob`, `ex`, `io`, `rtl`, `xc`), wire it into `exports.rs`, update
  [Kernel exports](hw/kernel-exports.md) (and `crates/xb-kernel/STUBS.md` if replacing a stand-in),
  and add a unit or KVM guest-code test.
- **Keep savestates backward-compatible:** Never change an existing section's layout in place; bump
  the section version (or `xb_kernel::STATE_LAYOUT` for guest-memory layout changes) and keep the
  old reader passing `the_saved_layout_of_...` tests ([Savestates](savestates.md)).
- **Update docs with code:** Any change to architecture, hardware behavior, settings, or
  performance mechanisms updates the matching page in `docs/` in the same commit.

## Developer reference (Rustdoc)

Rustdoc is not published on emuforge.org; build it locally including private items with:

```sh
cargo doc --workspace --no-deps --document-private-items --locked
```

Open `target/doc/xb_core/index.html` as the entry point to the machine API. Each crate's `README.md`
documents what that crate owns, its invariants, and its `unsafe` boundary.

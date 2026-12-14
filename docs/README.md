# xbemu

xbemu is an original Xbox emulator core written in pure Rust. It runs games and homebrew directly
from a disc image: there is no BIOS to supply and no dashboard to boot, because the Xbox kernel
(`xboxkrnl.exe`) is reimplemented on the host.

These pages are built from the `docs/` folder of [the repository](https://github.com/emuforge/xbemu)
at `main`. Per-game test results live in the
[compatibility database](https://emuforge.org/emulators/xbemu/compatibility/), never in these pages.

## Using and building

- **[Using xbemu](using.md)**: running titles, controls, menu settings, savestates, and platform notes.
- **[Status](status.md)**: what subsystems and apps are implemented, commandments remaining, and known gaps.
- **[Features](features.md)**: emuforge base features, Xbox hardware coverage, and optional extras.
- **[Development](development.md)**: building, `tools/check.sh`, tests, `xbemu-lab`, log analysis, and contributor workflow.
- **[Releasing](releasing.md)**: CI workflows, published artifacts for each platform, and local release builds.
- **[Releases](releases.md)**: versioned release notes and alpha baseline highlights.

## Design

- **[Architecture](architecture.md)**: crates, threads, clocks, memory map, synchronization, and the front-end API.
- **[Performance](performance.md)**: hot-path optimizations across CPU, kernel, GPU, APU, and memory, and how correctness is preserved.
- **[Savestates](savestates.md)**: versioned `forge-state` sections, `STATE_LAYOUT` checks, and cache-partition storage.
- **[How it was made](how-it-was-made.md)**: owner decisions, agent work, the pure-Rust rewrite, and verification caveats.

## Hardware and formats

- **[The hardware](hw/README.md)**: system map linking the CPU backends, memory and write tracking,
  HLE kernel runtime and export table, NV2A front end / shaders / Vulkan renderer, MCPX APU and
  DSP56300, storage namespace, USB/XID controllers, legacy ports, and disc/executable formats.

xbemu is derived from xbased, hakuX, and xemu and is licensed under the GNU General Public License,
version 3 or later. Full credits are in [Attribution](../ATTRIBUTION.md). No game, BIOS, or other
console data is included.

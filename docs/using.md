# Using xbemu

How to run titles, configure controls and settings, manage savestates, and use xbemu across
supported platforms.

## Starting a title

xbemu opens original Xbox disc images in `.cci` (single file or split set), `.xiso`, or raw `.iso`
format. Your disc image is the only file required: there is no BIOS or dashboard to install.

- **Graphical picker:** start `xbemu` with no arguments (from your desktop menu, Finder/Dock on
  macOS, or the app icon on Android) to open a native file picker.
- **Command line:**

```sh
xbemu path/to/game.cci [options]
```

Common command-line options (shared across `forge-app` emulators):

| Option | Effect |
|---|---|
| `--data-dir DIR` | Override the data folder (hard disk, EEPROM, caches, states, settings) |
| `--fullscreen` | Start in fullscreen and save the setting |
| `--volume N` | Set output volume (`0` to `100`) for this run |
| `--state N\|FILE` | Start directly from savestate slot `0`..`9` or a `.state` file |
| `--log LEVEL` | Log verbosity: `off`, `error`, `warn`, `info` (default), `debug`, `trace` |
| `--frames N` | Exit after `N` presented frames (for automated runs) |
| `--screenshot-at N` | Save a screenshot at frame `N` |
| `--screenshot-dir DIR` | Directory for screenshots (default: `screenshots/` in the data folder) |
| `--env NAME=VALUE` | Set an environment variable for this run (see [Development](development.md)) |
| `--control[=PATH]` | Open a local Unix control socket alongside the window |
| `--core` | Run headless-menu mode driven by JSON over stdin/stdout for a front end |
| `--install-desktop` | Install the Linux desktop entry and icon in `~/.local/share` |
| `--version`, `--help` | Print build version/commit or command-line help |

Exit codes: `0` normal exit, `1` title failed to boot, `2` invalid command-line arguments, `3`
title stopped with an error or exited on its own.

## Controls

Up to four USB gamepads are supported through `gilrs` (with pressure-sensitive analog face buttons,
analog triggers, and dual-motor rumble). The keyboard plays port 1. Every binding can be customized
from the menu's **Controls** page and is saved to `controls.txt`.

### Emulator hotkeys

| Key / Input | Action |
|---|---|
| `F1`, `Escape`, or gamepad Guide button | Open or close the menu (pauses the title) |
| `F2` / `F4` | Save / load state in the current slot |
| `F6` / `F7` | Previous / next savestate slot (`0` to `9`) |
| `F11`, `Alt+Enter`, or double-click | Toggle fullscreen |
| `F12` | Save a JPEG screenshot |

The Xbox has no hardware reset button: **Reset game** in the menu powers the console off and boots
the disc again in the same process. Fast forward and rewind are not available because the Xbox runs
asynchronously on its own threads.

### Default Xbox controller mapping

| Gamepad (by position) | Keyboard | Xbox controller |
|---|---|---|
| South / East / West / North | `Z` / `X` / `C` / `V` | A / B / X / Y (analog) |
| Left / Right shoulder | `1` / `2` | White / Black (analog) |
| Left / Right trigger | `Q` / `E` | Left / Right trigger (analog) |
| Start / Select | `Enter` / `Backspace` | Start / Back |
| Left / Right stick click | `F` / `H` | Left / Right thumb |
| D-pad | Arrow keys | D-pad |
| Left / Right stick | `W A S D` / `I J K L` | Left / Right analog stick |

## Settings

Press `F1`, `Escape`, or the gamepad Guide button in standalone mode to open the shared
`forge-app` mini-frontend pause menu. It supports gamepad, keyboard, mouse, and touch navigation
across 16 languages (matching the OS locale automatically), with DPI-aware landscape and portrait
layouts, ten savestate slot cards with thumbnails, and categorized display, audio, core, controls,
and touch settings.

The menu contains shared `forge-app` settings (Fullscreen, Aspect, VSync, Show FPS, Volume, Rumble)
plus the Xbox-specific settings below (defined in `apps/xbemu/src/lib.rs`):

| Setting | Values (default first unless noted) | Applies |
|---|---|---|
| Render scale | `1x` to `4x` (default `1x`) | Immediately |
| Widescreen | Off (default) / On | On reset |
| FXAA | Off (default) / On (built in via the `aa` extra) | Immediately |
| Anisotropic filter | Game (default), `2x`, `4x`, `8x`, `16x` | Immediately |
| Disc speed | Console, Fast (default) | Immediately |
| 3D audio (HRTF) | On (default) / Off | Immediately |
| AV cable | Component (HDTV) (default), Composite, S-Video, SCART (RGB), VGA | On reset |
| Region | Auto (default), North America, Japan, Rest of World | On reset |
| PAL-60 | Off (default) / On | On reset |
| Audio DSP | Standard (default), Full DSP | On reset |
| Prebuild shaders | On (default) / Off | On reset |
| Performance profile | On (default) / Off (Linux power-profiles hold) | Immediately |
| CPU backend | Auto (default), KVM, Translator | On reset |

**Aspect** defaults to the console's shape: 4:3 for standard definition, 16:9 when a title enables
anamorphic widescreen, and native pixel shape in HD modes (720p/1080i).

## Data directory and savestates

Default location: `$XDG_DATA_HOME/xbemu` (or `~/.local/share/xbemu`) on Linux, standard app data
paths on macOS/Windows, and app-private storage on Android.

| Path | Contents |
|---|---|
| `settings.txt`, `controls.txt` | Saved menu settings and controller bindings (`name = value`) |
| `eeprom.bin` | Console EEPROM, generated automatically on first boot |
| `hdd/Partition1/` | Data partition (`E:`, including title saves under `UDATA/<title id>`) |
| `hdd/Partition2/` | System partition (`C:`) |
| `hdd/cache/<title id>/` | Per-title cache partitions (`Partition3` to `Partition5`) and raw sectors |
| `cache/` | Per-title Vulkan pipeline caches, SPIR-V packs, and pipeline recipes |
| `screenshots/` | Screenshots captured with `F12` |
| `states/<game id>/` | Ten savestate slots (`slotN.state`, `slotN.bmp`, `slotN.needs`) and deduplicated cache files in `files/` |

Deleting the data directory gives a factory-new console. Loading a savestate restores the title's
cache partitions (`Partition3` to `Partition5`) but **never overwrites saved games** on
`Partition1`. See [Savestates](savestates.md) for format details and limitations.

## Platform notes and the emuforge ecosystem

- **Linux (x86-64 and arm64, glibc and musl):** Requires a Vulkan 1.1+ driver at run time. On
  x86-64 the default CPU backend is the x86-64 translator; on arm64 it is the interpreter with the
  AArch64 JIT. When `Performance profile` is on, xbemu asks the host's power-profiles service to
  hold its performance profile while a title runs and releases it on exit.
- **Windows (x86-64):** Portable `.zip` with static MSVC CRT. Requires a Vulkan 1.1+ driver. Uses
  the portable Rust interpreter backend (the x86-64 translator is Linux-only today).
- **macOS (Apple silicon, macOS 12+):** Unpack `xbemu.app` from the `.zip`. MoltenVK is bundled in
  `Contents/Frameworks` so no separate Vulkan SDK is needed. Uses the interpreter with AArch64 JIT
  (requires `com.apple.security.cs.allow-jit` when signed with hardened runtime). Pre-releases are
  ad-hoc signed; allow the app once in Privacy & Security or remove the quarantine attribute.
- **iOS (arm64):** Sideload the unsigned/ad-hoc `.ipa` (which bundles `MoltenVK.framework`). Uses
  the portable Rust interpreter on iOS.
- **Android (arm64):** Install the `.apk`. Picked files are opened through Android's document
  provider; a split CCI can only open its first part through the picker because sibling files are
  not accessible to the app.
- **[emuforge frontend](https://emuforge.org/frontend/) and `xbemu-core`:** Every release publishes
  a dynamic `forge-c` library (`libxbemu_core.so`, `libxbemu_core.dylib`, `xbemu_core.dll`, or
  `xbemu_core.framework`) implementing `emuforge.h`. The multi-system `emuforge` app downloads the
  SHA-256-verified `xbemu-core` on demand and shares hard-disk saves and savestates with standalone
  builds.
- **[emuserver](https://emuforge.org/server/):** Self-hosted library server that streams xbemu
  titles to any browser via Linux 3-slot DMA-BUF zero-copy video encoding, pairs with the `emuforge`
  app for native playback with on-demand disc streaming, and syncs saves and savestates across
  devices.
- **No WebAssembly or libretro build:** xbemu is a native multi-threaded Vulkan/JIT live core, so
  no WebAssembly (`wasmemu`) or libretro package is built; browser playback is provided through
  `emuserver` server streaming ([Status](status.md#why-xbemu-is-not-a-libretro-or-webassembly-core-yet)).

# xbemu (the standalone app)

**The app is forge's** (`forge-app`, MPL-2.0): the window, the menu, the keys,
the gamepads, sound, savestate slots, screenshots and the settings file are
the same as in every emuforge emulator. This crate says what the Xbox is and
joins `xb-core` to forge-app through a thin layer. It is
`#![forbid(unsafe_code)]`.

| File | What it does |
|---|---|
| `src/lib.rs` | The Xbox as data for forge-app: its buttons (the eight pressure-sensitive ones first, then the digital ones in the order of their bits), its two sticks, its settings, the `EMULATOR`/`CORE` definitions, desktop entry, and `android_main`. |
| `src/main.rs` | Thin desktop binary entry point forwarding to `xbemu::main()`. |
| `src/game.rs` | forge-app's `Console` over `xb_core::Core`. The console runs by itself (`Pace::Own`): the renderer wakes the app when it has a new picture, `step` hands the core the controllers and never waits, the menu stops the title (`Console::run`), and the sound goes from the APU's thread straight into forge-app's `SoundFeed`. Pictures are shared with forge-app's OpenGL without a copy where both are on the same GPU and driver, and go through memory otherwise. |
| `src/migrate.rs` | What the app before forge-app kept, read once into forge-app's files (below). |

## Usage

```
./xbemu path/to/game.cci [options]          # from a checkout (builds if needed)
cargo run --release -p xbemu -- game.cci    # the same thing
```

A game is a `.cci`, `.iso` or `.xiso` image. A split CCI is found by its
first part. `xbemu --help` lists the options, which are forge-app's:

| Option | Meaning |
|---|---|
| `--data-dir DIR` | Where the console's hard disk, the caches, states, screenshots and the settings are. Default: `$XDG_DATA_HOME/xbemu`, or `~/.local/share/xbemu`. |
| `--fullscreen` | Start in fullscreen, and keep the setting. |
| `--volume N` | 0 to 100, for this run. |
| `--state STATE` | Start from a savestate: a slot's number (0 to 9) or a file. |
| `--log LEVEL` | `off`, `error`, `warn`, `info` (default), `debug`, `trace`. |
| `--frames N` | End after N pictures of the title (automated runs). |
| `--screenshot-at N` | Save a screenshot after N pictures (automated runs). |
| `--screenshot-dir DIR` | Where screenshots go. Default: `screenshots/` in the data folder. |
| `--env NAME=VALUE` | Sets an environment variable for this run, such as a developer switch (`docs/development.md`). |
| `--control[=PATH]` | Lets programs control the running title through a Unix socket (below). |
| `--core` | A core for a front end, which loads titles and controls them with JSON on standard input and output (below). |
| `--install-desktop` | Adds the app to the desktop's menu, with its icon, in `~/.local/share`. |
| `--install-libretro DIR` | forge-app's, for every emulator. xbemu has no libretro core yet (`docs/status.md`), so it says that there is nothing to install. |
| `--version`, `--help` | |

An option's value can also be written `--name=value`.

The status at the end is 0, 1 when the title did not boot, 2 when the command
line is wrong, or 3 when the title stopped with an error. A title that ends by
itself (it went back to the dashboard, or did nothing but restart) stops the
same way: the menu opens with the reason, and Reset game boots it again.

## Programs and front ends: `--control` and `--core`

Both are forge-app's, the same as in every emuforge emulator, with the
messages of the harness's
[`guides/frontends.md`](https://github.com/emuforge/harness/blob/main/guides/frontends.md):
one JSON object on each line, a call with an `id`, its answer, and events that
say what happened (`game_started`, `paused`, `state_saved`, `reset`,
`game_ended` and so on). `hello` gives the controller's buttons, every setting
with its values, and the calls.

- **`--control`** keeps the app as it is, with its window, menu and keys, and
  also opens a Unix socket (the user's only, never a network port) at `PATH`,
  or in `$XDG_RUNTIME_DIR/emuforge`; the log says where. A script connects,
  sends calls and hears the events, and more than one can be connected.
- **`--core`** starts with no title and no menu: the front end is in charge.
  The program says `hello` on standard output, the front end sets the settings
  it wants and sends `load` with a disc image's path. The title plays in a
  window of the program's own, with its own sound. The app's keys do nothing,
  and no `settings.txt` or `controls.txt` is read or written. `unload` turns
  the console off, and a `load` after it boots the same disc or another in the
  same process. When standard input closes, the console is turned off and the
  program ends. Logs go to standard error.

What xbemu answers, as tested on a hidden screen with three discs (KVM, the
renderer on the host's GPU, the window's OpenGL in software):

| Call | xbemu |
|---|---|
| `hello`, `info`, `settings`, `set`, `controls`, `default_controls`, `paths`, `slots` | answered. `set` says `waits: true` for Widescreen and CPU backend, which are used at the next reset |
| `save_state`, `load_state` | answered, to a slot (with its hard disk files kept once beside the slots) or to a file that has all of the state. A state of another title is refused, and an empty slot is `empty_slot` |
| `pause`, `resume` | answered: the title stops as it does for the menu, and no frames are counted while it is held |
| `reset` | answered, always as `power`: the Xbox has no reset button, so the console is turned off and booted again, in the same process |
| `screenshot` | answered, with the picture that is shown |
| `quit` | answered; the app ends with status 0 |
| `memory`, `read_memory`, `write_memory` | `memory` is an empty list, and the other two are refused with `not_supported`: xbemu does not name its memory for tools yet. The guest's RAM is written by the console's own threads while it runs, so a read would need the title held first |
| `load`, `unload` | only with `--core` |

The console runs by itself, on its own threads, so there is no call that steps
it a frame at a time. `--core` does not hand pictures or sound to the front
end yet: they stay in the program's window and on its sound device.

## Controls

forge-app's keys: F1, Escape or a gamepad's Guide button open the menu, F2
and F4 save and load a state, F6 and F7 choose the slot, F11, Alt+Enter or a
double click toggle fullscreen, F12 takes a screenshot. The Xbox has no reset
button: Reset game in the menu turns the console off and on, in the same
process. There is no fast forward, as the console runs by itself.

The controller, by position (emuforge's button mapping):

| Gamepad | Keys | Xbox |
|---|---|---|
| South, east, west, north | Z, X, C, V | A, B, X, Y |
| Left and right shoulder | 1, 2 | White, Black |
| Left and right trigger | Q, E | Left and right trigger |
| Start, select | Enter, Backspace | Start, Back |
| Stick clicks | F, H | Left and right stick pressed |
| D-pad | arrows | D-pad |
| Sticks | W A S D, I J K L | Sticks |

A, B, X, Y, Black, White and the triggers say how far they are pressed: a
gamepad's value where it has one, all the way for a key or a button that has
only on and off. Rumble drives a gamepad's two motors, the strong one with the
console's left motor and the weak one with its right. The menu's Controls page
changes the mapping, which is kept in `controls.txt`.

## Settings

The menu has forge-app's settings (Fullscreen, Aspect, VSync, Show FPS, Volume,
Rumble) and the console's own (in `src/lib.rs`): Render scale, Widescreen, FXAA
(via the default-built `aa` extra), Anisotropic filter, Disc speed, 3D audio
(HRTF), AV cable, Region, PAL-60, Audio DSP, Prebuild shaders, Performance
profile, and CPU backend. See `docs/using.md#settings` for defaults and which
settings apply immediately vs on reset. Aspect is the console's own shape by
default: 4:3 for a picture in standard definition, 16:9 when the title draws
anamorphic widescreen, and the picture's own shape in high definition. The
settings are in `settings.txt`, as forge-app writes it.

## Data

In the data folder:

| Path | What it is |
|---|---|
| `hdd/` | The console's hard disk, for all titles, with each title's saved games in it. |
| `eeprom.bin` | The console's EEPROM, beside the hard disk. |
| `cache/` | The renderer's shader and pipeline caches. |
| `states/<game id>/` | A title's slots: `slot<N>.state` and its picture `slot<N>.bmp`. The files of the title's cache partitions that the states need are kept once in `files/`, by the names of their hashes, and `slot<N>.needs` lists those of each slot. A file that no slot needs is deleted. |
| `settings.txt`, `controls.txt` | forge-app's settings and controls. |
| `screenshots/` | F12's screenshots. |

**What the app before forge-app kept is read once** (`src/migrate.rs`), and
nothing old is changed or deleted:

- A `settings.txt` in the old form (it has `menu_combo`) is copied to
  `settings.before-forge-app.txt`, and written again in forge-app's form with
  the same values.
- A title's old slots (`states/<title id>/`, with `disk/` and `slot<N>.disk`)
  are put into its new folder the first time the title is opened and the new
  folder is not there yet. Their hard disk files are linked, or copied where
  the file system cannot link them.

## Build needs

Linux: ALSA and udev development files (`libasound2-dev`, `libudev-dev` on
Debian) for forge-app's `cpal` and `gilrs`. At run time, a Vulkan loader for
the renderer and OpenGL for forge-app's window.

## Tests

```
cargo test -p xbemu
```

The unit tests cover the conversion of the old settings. forge-app's own tests
cover the window, the menu, the keys and the slots. The app as a player sees
it is checked with the harness's test-app playbook (forge's `tools/drive.py`
on a hidden screen, where pictures go through memory).

# xbemu-lab (the compatibility lab)

Runs titles without a window, to find out what they do: unattended over a
whole collection, live driven by an agent, or in the standalone app for human
playtesting (`play` and `played`). What it finds is published through
[xbemu-compatibility](https://github.com/emuforge/xbemu-compatibility) and
shown on [emuforge.org](https://emuforge.org/emulators/xbemu/).

A front end like the standalone app: of the emulator's crates it uses
`xb-core` alone. It has no `unsafe`. The parts that know nothing of the
Xbox are [forge](https://github.com/emuforge/forge)'s. It opens no window, plays
no sound and reads no gamepad. It needs a Vulkan driver with
`VK_EXT_headless_surface` (Mesa's have it). Live sessions need a Unix host.

```sh
cargo build --release -p xbemu-lab
target/release/xbemu-lab help
cargo test -p xbemu-lab
```

## Over a collection

```sh
xbemu-lab identify ~/games --count 20
xbemu-lab sweep ~/games --jobs 4
xbemu-lab summary
xbemu-lab sweep ~/games --again crashed
python3 -B tools/bucket_sweep.py local/lab
```

Each title runs in its own process for 45 seconds and is killed if it does
not end. Once it shows a picture, the first half alternates Start and A to
move past title screens and menus; the second half alternates directional
holds (`lsright` + `right`) and A without Start so in-game titles are not
paused. `sweep.json` is checkpointed atomically every few seconds so hangs
and crashes keep their partial progress, and `sweep.stderr` / `sweep.log`
errors are extracted into `why`.

Each run records local diagnostic telemetry (`audio_peak`, `audio_frames`,
`flips`, `draws`, `draws_joined`, `restarts`, `guest_cpu_pct`, `avg_fps`,
`last_picture`, `went_black`, `tail_static_seconds`) alongside `last.jpg` and
up to two chosen `sceneNN.jpg` pictures (quality 80 JPEG). None of those local
fields or host paths are ever written to published batches. Use
`tools/bucket_sweep.py` to cluster sweep failures and diff two sweeps for
regressions (`--compare BASELINE_DIR`).

A sweep takes the titles this build has not run, so one that was stopped goes
on where it was; `--again OUTCOME` reruns a specific failure class, and
`--count N` takes an evenly stratified sample across the library.

More jobs do not change what a title does until the host runs out of
processor or GPU, but they do change how fast it runs. **A sweep measures no
speed**: measure a title's speed with nothing else running.

## Human playtesting (`play`, `played`, `list`)

`list` outputs tab-separated `id`, `release`, `title`, and `path` for
`./harness games xbemu`. `play` launches the standalone `xbemu` binary with
`--play-record` (and optional `--state` / `--control`), and `played` records
the player's observed stage (`nothing`, `picture`, `responds`, `in-game`, or
`playable`) validated against what the app recorded.

## Live

```sh
xbemu-lab serve game.cci        # prints the session's folder; runs until quit
xbemu-lab ask SESSION 'wait 9000; press start; wait 2000'
```

`--cpu translator` (or `kvm`) runs a session or a sweep on that CPU backend,
to see what a change does on each; `auto`, the default, is the translator on
Linux x86-64 and the interpreter elsewhere, matching the standalone app.

`serve` prints JSON containing `session`, `pid`, and `commit`, and writes
`<session>/pid` beside `<session>/socket` so profiling scripts can attach
cleanly without `pgrep`. Each `ask` reply also includes current `counters`
(`flips`, `guest_cpu_ns`, `restarts`).

Each answer names a picture (`view`) of what the title now shows. **The
title is paused between requests**, so time taken to look and think does
not pass for it. A session ends by itself after 15 minutes without a
request, or two hours.

| Command | Does |
|---|---|
| `press BUTTONS [HOLD_MS [RUN_MS]]` | holds buttons joined by `+`, then runs (130 and 400 ms) |
| `wait [MS]` | runs (1000 ms; 120000 at most) |
| `settle [MAX_MS [STILL_MS]]` | runs until the picture keeps still (15000 and 1500 ms); a fade or a black screen between two others can keep still too |
| `save [NAME]`, `load [NAME]` | a savestate in the session's folder; the name is letters and digits |
| `mark [NAME]` | learns this screen as a point of the route (below) |
| `prove [MS]` | measures whether input reaches the title (below) |
| `quit` | ends the session |

Buttons: `a b x y black white lt rt start back up down left right lthumb
rthumb`, the sticks as `lsleft lsright lsup lsdown` and `rsleft rsright rsup
rsdown`, and `none`.

The console's hard disk stays in the session's folder. Many titles force a
long introduction, a profile or both until there is a saved game, so reach
a save once: the next session of that title starts from it. A profile alone
may not be enough.

## What counts as evidence

`prove` makes a savestate and runs the title from it three times each with
no input, with the left stick held left and held right. It is a proof when
the pictures differ between inputs by clearly more than between runs with
the same input. The title is then put back to where it was.

- Prove while the player can act. A cutscene, a player knocked down or a
  parked car rightly proves nothing: drive off first, then prove.
- A menu answers the stick too. A proof says that input arrives; that it
  was the game has to be seen. End the session, then vouch via a single
  session folder (`xbemu-lab vouch SESSION --by agent`) or a batch JSON file
  (`xbemu-lab vouch FILE --by agent --out DIR`).

| Stage | Needs |
|---|---|
| `nothing` | |
| `picture` | a picture; an unattended run never says more |
| `responds` | a proof |
| `in-game` | a proof, and an agent or a person who saw the game |
| `playable` | a human playtest to the end, or a credited movie |

## Routes (experimental)

`mark NAME` in a live session learns the screen that is shown, by what keeps
still in it, and the session writes its `route.json`: wait for each screen
marked, then do what was done next. `xbemu-lab replay IMAGE ROUTE --times 6`
follows it from a new console and then leaves the title alone, to see
whether it keeps going.

## Profiling (`profile`)

```sh
xbemu-lab profile game.cci --load gameplay --warmup 1000 --seconds 7 --out local/prof
xbemu-lab profile game.cci --state /path/to/slot0.state --hold rt --seconds 7
```

Boots the title headlessly, optionally loads a named checkpoint (`--load`, from
`<session>/<name>.state`) or an explicit `.state` file (`--state`, automatically
using a sibling `files/` directory if present), runs `--warmup` ms, then
measures `--seconds` without taking screenshots. Prints a single JSON object
with `flips`, `flips_per_s`, `guest_cpu_ms`, `guest_cpu_pct`,
`cpu_ms_per_frame`, and (on Linux) per-thread CPU usage sampled from
`/proc/self/task`. Use `tools/profile.py` for `perf` symbol breakdowns and
alternating A/B comparisons (`docs/performance.md`).

## Publishing results

```sh
xbemu-lab pack local/batches/first --database ../xbemu-compatibility
```

This writes a new folder with this build's runs: `<batch>.json`, and
`<batch>.tar` with up to two pictures of each swept title. It needs a build
of a commit, with no local changes, so that anyone can build it again; push
the commit. Look at the pictures and the JSON before publishing.

Everything else stays on this machine. A published run has a fixed set of
fields ([forge](https://github.com/emuforge/forge)'s `data.rs`): the title,
its release, how far it got and how it ended. A batch adds the build and the
kind of host: system, processor, and the graphics processor's PCI id.

A sweep replaces its own earlier pictures and record of a title, and clears
the console data it made for the run. It touches nothing else.

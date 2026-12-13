# Roadmap

Where xbemu is going. `docs/status.md` says where it is.

## Aims

- Run original Xbox games and homebrew straight from a disc image, with the
  console's kernel reimplemented on the host: no BIOS, no dashboard.
- A core in pure Rust, with no vendored C/C++ code.
- Full speed on modest hardware, and wide compatibility, measured title
  by title.
- A core that keeps
  [emuforge's ten commandments](https://github.com/emuforge/harness/blob/main/guides/commandments.md),
  with emuforge's own interface. `docs/status.md` lists those it does not keep
  yet.
- **One binary for each platform,** and how it is started decides what it is:
  standalone, as it is now; `--core`, with the menu off and a front end in
  charge of its settings; a library with the C API; or a libretro core
  ([how](https://github.com/emuforge/harness/blob/main/guides/frontends.md)).
- A pure core: the base that every emuforge core has.
  [Extras](https://github.com/emuforge/harness/blob/main/guides/commandments.md#extras),
  such as HD textures, shaders, anti-aliasing and frame rate changes, are
  optional crates that plug in at the app layer or outside `crates/`.
  `forge-extra-aa` (FXAA) is already wired into `apps/xbemu` and
  `apps/xbemu-core`; core plug points for further extras come after the modes
  below.
- Builds for every platform the CPU and GPU back ends reach, published from
  GitHub: a pre-release from every commit to `main`, a stable release from
  every version tag.

## Order of work

1. **Compatibility.** More titles: missing kernel exports first, then what
   each title needs.
2. **The modes of the one binary.** The standalone app is forge-app's, and so
   are `--core` and `--control`, while `apps/xbemu-core` already publishes the
   dynamic `forge-c` (`emuforge.h`) library. Next, `--core` hands its pictures
   to the front end (the core already shares them on the GPU or through memory),
   followed by unifying the modes and supporting the shared libretro adapter
   (`docs/status.md` says what libretro still needs). All of them use forge's
   standard wrapping.
3. **Performance.** First the one
   [standard build](https://github.com/emuforge/harness/blob/main/guides/commandments.md#the-standard-build)
   and an automatic measurement of it. Then work where a measurement shows a title
   bound by the emulator.
4. **Platforms**, below.

## Platforms

| Platform | CPU back end | State |
|---|---|---|
| Linux x86-64 (glibc) | translator (KVM a developer option) | supported; AppImage, tarball, lab, and `forge-c` core from CI |
| Linux x86-64 (musl) | translator (KVM a developer option) | supported; AppImage, tarball, lab, and `forge-c` core from CI |
| Linux arm64 (glibc and musl) | interpreter with AArch64 JIT | pre-release AppImage, tarball, lab, and `forge-c` core from CI |
| Windows x86-64 | interpreter (translator later) | pre-release zip and `forge-c` core from CI |
| Android arm64 | interpreter with AArch64 JIT | pre-release APK and `forge-c` core from CI |
| macOS arm64 | interpreter with AArch64 JIT + MoltenVK | pre-release `.app` `.zip` and `forge-c` core from CI; heavier scenes not at full speed yet |
| macOS x86-64 | translator or x86-64 JIT, not ported yet | later |

Host-specific code sits behind `cfg` in named modules so each of these is an
addition, not a restructuring.

## The emuforge model

xbemu is the first emulator of emuforge. `emuforge.org` is the one domain,
and every emulator works the same way: an emulator's repository, a
`<emulator>-compatibility` repository with its database, and what they all
share ([forge](https://github.com/emuforge/forge), whose README says how it
fits together). Adding an emulator changes nothing shared.

It is there to keep the emulator running titles, most of all to catch a
change that breaks one. No workflow runs a title, since none can have the
game: people do, with their agents or without, on their own discs.

1. A build runs the titles. What it finds is proposed as a pull request,
   and a maintainer merges it.
2. A title that did better before is run again. If it still fails, it gets
   an issue here.
3. The cause that stops the most titles is fixed in general, and the titles
   it stopped are run again, with some that worked.

Planned, in this order:

- **Routes** to a point in a title where it can be left alone, found once and
  replayed with no model. Getting there and lasting there is the test. Titles
  do not play the same on every host, so nothing depends on what happens
  next being the same. A saved game skips a long introduction.
- **Speed** at a route's end, as a hint: it does not decide whether a title
  passes. Two builds are compared on one machine, one title at a time.
- **Players' verdicts**, shown beside the automated results. Neither replaces
  the other.

## Testing and automation

- Unit and cross-check tests run in CI on every change. CI has no game data
  and no GPU.
- Tests that boot a real title run locally, on the developer's own images
  (`titles/README.md`).
- Planned: fuzzing of the formats and savestates, homebrew test programs in
  CI on a software Vulkan driver, and benchmarks tracked over time.

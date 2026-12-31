# Releasing

What the repository's workflows build, and where it ends up.

## Pre-releases and stable releases

A push to `main` runs the checks and release builds (`ci.yml`), which delegate
to `emuforge/forge`'s shared `emulator.yml` and `emulator-release.yml`
workflows. When every job passes, it publishes a GitHub pre-release named by
the commit's short hash (prefix `xbemu-<commit>`). Pushing a version tag (such
as `0.0.1` or `v0.1.0`) publishes a stable release with clean filenames
(prefix `xbemu`).

Its notes are the tag's message (or commit's message for a pre-release), and
then the CI report. Its files (shown with `<prefix>` = `xbemu-<commit>` on
`main` or `xbemu` on a stable tag):

| File | What |
|---|---|
| `<prefix>-x86_64-linux-glibc.AppImage`, `.tar.gz` | standalone Linux x86-64 app (glibc 2.28+) |
| `<prefix>-x86_64-linux-lab.tar.gz` | compatibility lab for Linux x86-64 (glibc 2.28+) |
| `<prefix>-x86_64-linux-core.zip` | dynamic `forge-c` core (`libxbemu_core.so`) for Linux x86-64 glibc |
| `<prefix>-aarch64-linux-glibc.AppImage`, `.tar.gz` | standalone Linux arm64 app (glibc 2.28+) |
| `<prefix>-aarch64-linux-lab.tar.gz` | compatibility lab for Linux arm64 (glibc 2.28+) |
| `<prefix>-aarch64-linux-core.zip` | dynamic `forge-c` core (`libxbemu_core.so`) for Linux arm64 glibc |
| `<prefix>-x86_64-linux-musl.AppImage`, `.tar.gz` | standalone Linux x86-64 app (musl / Alpine) |
| `<prefix>-x86_64-linux-musl-lab.tar.gz` | compatibility lab for Linux x86-64 (musl) |
| `<prefix>-x86_64-linux-musl-core.zip` | dynamic `forge-c` core (`libxbemu_core.so`) for Linux x86-64 musl |
| `<prefix>-aarch64-linux-musl.AppImage`, `.tar.gz` | standalone Linux arm64 app (musl / Alpine) |
| `<prefix>-aarch64-linux-musl-lab.tar.gz` | compatibility lab for Linux arm64 (musl) |
| `<prefix>-aarch64-linux-musl-core.zip` | dynamic `forge-c` core (`libxbemu_core.so`) for Linux arm64 musl |
| `<prefix>-arm64-macos.zip` | macOS app for Apple silicon: unpack and move `xbemu.app` to Applications |
| `<prefix>-arm64-macos-core.zip` | dynamic `forge-c` core (`libxbemu_core.dylib`) for macOS arm64 |
| `<prefix>-arm64-ios.ipa` | unsigned/ad-hoc iOS arm64 app with bundled `MoltenVK.framework` for sideloading |
| `<prefix>-arm64-ios-core.zip` | dynamic `forge-c` core (`xbemu_core.framework`) for iOS arm64 |
| `<prefix>-x86_64-windows.zip` | portable Windows x86-64 app (`xbemu.exe` with static MSVC CRT) |
| `<prefix>-x86_64-windows-core.zip` | dynamic `forge-c` core (`xbemu_core.dll`) for Windows x86-64 |
| `<prefix>-arm64-android.apk` | Android app for arm64 devices |
| `<prefix>-arm64-android-core.zip` | dynamic `forge-c` core (`libxbemu_core.so`) for Android arm64 |
| `SHA256SUMS` | the checksums of the above |
| `ci-report.json` | what CI did: each job, its result and its time. Added after the build, so it is not in `SHA256SUMS` and has no attestation |

Each file of the build carries a build provenance attestation:
`gh attestation verify <file> --repo emuforge/xbemu --signer-repo emuforge/forge` checks that this
repository's workflow built it from that commit. `xbemu --version` prints the
commit or version a binary was built from.

## The Linux builds

Both `glibc` and `musl` builds are published for `x86_64` and `aarch64`:

- **glibc:** built inside `forge`'s `manylinux_2_28` container
  (`../forge/release/Dockerfile`), targeting glibc 2.28 or newer (Debian 10,
  Ubuntu 18.10, Fedora 29, RHEL 8, SteamOS 3). `package-linux.sh` refuses any
  binary or core library that asks for a newer glibc symbol.
- **musl:** built inside `forge`'s Alpine 3.21 container
  (`../forge/release/Dockerfile.musl`) with dynamic musl linking
  (`-C target-feature=-crt-static`) so `dlopen` and `libxbemu_core.so` work on
  Alpine, Void musl, and similar distributions. `package-linux.sh` verifies
  every binary and core library links musl and zero glibc libraries.

The standalone binary links only the C runtime, `libasound`, and `libudev`.
Wayland, X11, and Vulkan are loaded at run time from the host so the host's
own GPU driver is used.

To build and verify locally from a checkout (requires Docker or Podman and a
sibling `forge` checkout):

```sh
../forge/release/build-linux.sh .
../forge/release/check-linux.sh xbemu target/release-linux/dist "$(git rev-parse --short=7 HEAD)-local"

LIBC=musl ../forge/release/build-linux.sh .
LIBC=musl ../forge/release/check-linux.sh xbemu target/release-linux-musl/dist "$(git rev-parse --short=7 HEAD)-local"
```

## The macOS build

`xbemu.app` runs on Apple silicon with macOS 12 or newer. It carries MoltenVK
(Vulkan on Metal) in `Contents/Frameworks`, so nothing else needs installing;
the renderer finds it there before any Vulkan loader on the system. The app is
forge-app's: its window draws with Metal, starting it from the Finder or the
Dock without a disc opens a file picker, and it declares Game Mode
(`LSSupportsGameMode`) so a gamepad's home button opens the app's menu. From a
terminal it takes the same arguments as on Linux
(`xbemu.app/Contents/MacOS/xbemu game.iso`, or `open -a xbemu --args game.iso`).

The build runs on a macOS runner with Homebrew's `molten-vk` and forge's
`release/build-macos.sh` (`ARCHS=arm64`, `MOLTENVK=brew`), which also packages
`libxbemu_core.dylib` as `<prefix>-arm64-macos-core.zip`. To build locally on a
Mac:

```sh
ARCHS=arm64 MOLTENVK=brew ../forge/release/build-macos.sh .
```

A pre-release is signed ad hoc, not by a developer: macOS keeps a copy
downloaded from the web from opening until it is allowed once, in System
Settings > Privacy & Security ("Open Anyway"), or with `xattr -dr
com.apple.quarantine /Applications/xbemu.app`. A release signed with a
Developer ID and notarized needs the hardened runtime and
`packaging/macos/xbemu.entitlements`, which lets the CPU backend generate code.

## The iOS, Windows, and Android builds

- **iOS (`arm64`):** built on a macOS runner via forge's `release/build-ios.sh`
  with Khronos `MoltenVK.framework` bundled (`ios_moltenvk: true`), producing an
  unsigned/ad-hoc `<prefix>-arm64-ios.ipa` for sideloading and
  `<prefix>-arm64-ios-core.zip` (`xbemu_core.framework`).
- **Windows (`x86_64`):** built on a Windows runner via forge's
  `release/build-windows.sh` with static MSVC CRT linking (`+crt-static`),
  verified in-box system DLL imports, embedded icon, and `emuforge_*` export
  checks on `xbemu_core.dll`.
- **Android (`arm64`):** built via forge's `release/build-android.sh`, which
  packages the signed APK and `libxbemu_core.so` as
  `<prefix>-arm64-android-core.zip`.

## Workflows

| Workflow | Runs on | Does |
|---|---|---|
| `ci.yml` | pull requests, pushes to `main`, version tags | calls `emuforge/forge`'s `emulator.yml` (format, clippy, tests, `bins` binary checks, docs check, cargo-deny) and `emulator-release.yml` (Linux x86-64/arm64 glibc + musl, macOS arm64, iOS arm64, Windows x86-64, Android arm64, and GitHub release publishing; no WebAssembly or libretro package) |
| `report.yml` | the end of each `ci.yml` run | calls `emuforge/forge`'s `build-report.yml`: posts the CI report on the release (`ci-report.json`), sends a Discord notification, and dispatches refreshes of `hub` and `emuforge.org` |

## What is published besides builds

- **Documentation and release links:** published to `emuforge.org/emulators/xbemu/` and `hub`
  automatically when `report.yml` dispatches refreshes (and on an hourly fallback timer).
- **Compatibility results:** published through pull requests to `xbemu-compatibility` after sweeps
  ([publish results](https://github.com/emuforge/harness/blob/main/guides/playbooks/publish-results.md)).

CI has no game data and no GPU: tests that need either pass there without
checking anything (`titles/README.md`).

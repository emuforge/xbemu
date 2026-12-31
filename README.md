<p align="center">
  <img src="assets/logo/xbemu-text.svg" alt="xbemu" width="420">
</p>

<p align="center">
  <a href="https://github.com/emuforge/xbemu/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/emuforge/xbemu/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/emuforge/xbemu/releases"><img alt="Pre-release" src="https://img.shields.io/github/v/release/emuforge/xbemu?include_prereleases&label=pre-release"></a>
  <a href="https://emuforge.org/emulators/xbemu/docs/"><img alt="Docs" src="https://img.shields.io/badge/docs-emuforge.org-8CE61C"></a>
  <a href="COPYING"><img alt="License: GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue"></a>
</p>

xbemu is an original Xbox emulator core written in Rust. It runs games and
homebrew straight from a disc image: there is no BIOS to supply and no
dashboard to boot, because the console's kernel is reimplemented on the host.

It is early. Pre-release builds are published for Linux (x86-64 and arm64,
glibc and musl), Windows (x86-64), macOS (Apple silicon), iOS (arm64), and
Android (arm64); `docs/status.md` says what works today.

- **Documentation:** <https://emuforge.org/emulators/xbemu/docs/>
- **Builds:** every commit to `main` publishes a pre-release on the
  [releases page](https://github.com/emuforge/xbemu/releases), with standalone
  packages and dynamic `forge-c` core libraries (`*-core.zip`) for Linux
  (x86-64 and arm64, glibc and musl AppImage and tarball), Windows (x86-64
  portable zip), macOS (Apple silicon `.app` in a `.zip`, with MoltenVK
  bundled), iOS (arm64 `.ipa` with MoltenVK bundled and `xbemu_core.framework`),
  and Android (arm64 APK). Running with no arguments opens a file picker to
  choose a disc image.
- **What games do on it:** <https://emuforge.org/emulators/xbemu/compatibility/>
- **All-in-one app:** [emuforge](https://emuforge.org/frontend/) runs xbemu and every other emuforge core on Linux, macOS, Windows, Android, and iOS, downloading SHA-256-verified `forge-c` cores on demand and sharing saves and savestates.
- **Self-hosted library:** [emuserver](https://emuforge.org/server/) streams xbemu games to any browser via Linux 3-slot DMA-BUF zero-copy encoding, pairs with the emuforge app for native playback with on-demand disc streaming, and syncs saves and savestates across devices.
- **Building from source:** [`docs/development.md`](docs/development.md)
- **To help,** with an agent or without, start from the
  [harness](https://github.com/emuforge/harness).

## Credits and license

xbemu is derived from [xbased](https://github.com/crazyriddler/xbased), which
builds on [hakuX](https://github.com/rfandango/hakuX) and
[xemu](https://github.com/xemu-project/xemu). It is licensed under the GNU
General Public License, version 3 or later ([`COPYING`](COPYING)). Full
credits are in [`ATTRIBUTION.md`](ATTRIBUTION.md).

No game, BIOS or other console data is included or distributed with xbemu.

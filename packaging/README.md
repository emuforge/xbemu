# packaging

What a platform's release needs beyond the binary, one folder a platform.

- `linux/`: the AppImage's desktop entry and icon (`xbemu.png` is
  `assets/logo/xbemu-icon.svg` at 256 pixels). `tools/package-linux.sh`
  puts them together; `docs/releasing.md` says what is published.
- `macos/`: the app's entitlements for a signed release and its icon
  (`xbemu.icns`, made from `assets/logo/xbemu-icon.svg` by
  `tools/macos-icon.sh`). `forge`'s `release/build-macos.sh` generates
  `Info.plist` and packages `xbemu.app` into a `.zip`.

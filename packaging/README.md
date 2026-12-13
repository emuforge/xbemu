# packaging

What a platform's release needs beyond the binary, one folder a platform.

- `android/`: the app icon and background (`forge`'s `tools/android-apk.sh`
  and `release/build-android.sh` package the APK).
- `linux/`: the AppImage's desktop entry and icon (`xbemu.png` is
  `assets/logo/xbemu-icon.svg` at 256 pixels). `forge`'s
  `release/build-linux.sh` puts them together; `docs/releasing.md` says what
  is published.
- `macos/`: the app's entitlements for a signed release and its icon
  (`xbemu.icns`, made from `assets/logo/xbemu-icon.svg` by
  `tools/macos-icon.sh`). `forge`'s `release/build-macos.sh` generates
  `Info.plist` and packages `xbemu.app` into a `.zip`.

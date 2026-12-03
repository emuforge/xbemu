//! xbemu's standalone mode on the desktop: all of it is the library's (`lib.rs`).
#![forbid(unsafe_code)]

#[cfg(not(target_os = "android"))]
fn main() -> std::process::ExitCode {
    xbemu::main()
}

/// Android starts the library (`android_main`), not a program.
#[cfg(target_os = "android")]
fn main() {}

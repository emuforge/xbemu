//! xbemu's standalone mode. **The app is forge's** (`forge-app`): this says what the Xbox is, and
//! joins `xb-core` to it through a thin layer ([`game`]). The window, the menu, the keys, the
//! gamepads, the sound device, the slots, screenshots and the settings file are forge-app's.
//!
//! The console runs by itself, on its own threads ([`forge_app::standalone::Pace::Own`]): the app
//! wakes when the renderer has a new picture, and the picture goes from the renderer's last pass
//! to the window without a copy where the GPU allows it.
//!
//! It is a library so that Android can load it, and a front end with several cores can take it
//! ([`CORE`]): the desktop's `main` (`main.rs`) and Android's `android_main` both start forge-app
//! with [`EMULATOR`].
#![deny(unsafe_code)]

mod game;
mod migrate;

use forge_app::standalone::{Axis, Button, Core, Emulator, Opens, Setting, Values};

const fn button(name: &'static str, pad: &'static str) -> Button {
    Button { name, pad }
}

/// **The controller's buttons.** The first eight say how far they are pressed, in the order of
/// the controller's report (`xb_core::pad::analog`), and the eight after them are its digital
/// buttons, in the order of their bits (`xb_core::pad::button`), so that both are copied as they
/// are. Each is where emuforge's button mapping puts it, by position.
pub static BUTTONS: [Button; 16] = [
    button("a", "south"),
    button("b", "east"),
    button("x", "west"),
    button("y", "north"),
    button("black", "r1"),
    button("white", "l1"),
    button("left_trigger", "l2"),
    button("right_trigger", "r2"),
    button("up", "up"),
    button("down", "down"),
    button("left", "left"),
    button("right", "right"),
    button("start", "start"),
    button("back", "select"),
    button("left_thumb", "l3"),
    button("right_thumb", "r3"),
];

/// How many of [`BUTTONS`] are pressure-sensitive: the first ones.
pub(crate) const ANALOG: usize = 8;

/// The two sticks, all the way each way for a key.
pub static AXES: [Axis; 4] = [
    Axis { names: ["left_stick_left", "left_stick_right"], pad: "left_x", keys: i16::MAX },
    Axis { names: ["left_stick_down", "left_stick_up"], pad: "left_y", keys: i16::MAX },
    Axis { names: ["right_stick_left", "right_stick_right"], pad: "right_x", keys: i16::MAX },
    Axis { names: ["right_stick_down", "right_stick_up"], pad: "right_y", keys: i16::MAX },
];

/// The emulator's name, which is also the name of its data folder.
pub(crate) const NAME: &str = "xbemu";

/// The console's own settings, by their places in [`SETTINGS`].
pub(crate) mod setting {
    pub const RENDER_SCALE: usize = 0;
    pub const WIDESCREEN: usize = 1;
    pub const FXAA: usize = 2;
    pub const ANISOTROPY: usize = 3;
    pub const DISC_SPEED: usize = 4;
    pub const CPU: usize = 5;
    pub const PERFORMANCE: usize = 6;
}

/// The anisotropic filter's values, by the setting's.
pub(crate) const ANISOTROPY: [u8; 5] = [0, 2, 4, 8, 16];

const fn own(
    name: &'static str,
    label: &'static str,
    values: Values,
    default: i32,
    at_reset: bool,
) -> Setting {
    Setting { name, label, values, default, at_reset, on_controls: false, excludes: "" }
}

/// **The console's settings.** The render scale is shown first (forge-app's `FIRST`). The
/// widescreen flag is read by a title when it starts, and the CPU is chosen when the console is
/// turned on: both wait for a reset. The others change at once.
pub static SETTINGS: [Setting; 7] = [
    own("render_scale", "Render scale", Values::Range(1, 4, 1, "x"), 1, false),
    own("widescreen", "Widescreen", Values::Toggle, 0, true),
    own("fxaa", "FXAA", Values::Toggle, 0, false),
    own(
        "anisotropy",
        "Anisotropic filter",
        Values::Choice(&["Game", "2x", "4x", "8x", "16x"]),
        0,
        false,
    ),
    own("fast_disc", "Disc speed", Values::Choice(&["Console", "Fast"]), 1, false),
    own("cpu", "CPU backend", Values::Choice(&["Auto", "KVM", "Translator"]), 0, true),
    own("host_performance", "Performance profile", Values::Toggle, 1, false),
];

const HELP: &str = "\
Keys: W A S D and I J K L (the sticks), arrows (D-pad), Z X C V (A B X Y),
      1 and 2 (White and Black), Q and E (the triggers), Enter (Start),
      Backspace (Back), F and H (the sticks pressed)
Gamepad: as an Xbox controller is, by position. A, B, X, Y, Black, White and the
      triggers say how far they are pressed. The controller's two motors rumble.
The console's hard disk and its saved games are in the data folder (hdd/), for
all titles. Widescreen tells titles that the console is set to 16:9; a title
reads it when it starts. The CPU backend is KVM where the host has it, or the
translator; --cpu chooses one for a run.";

/// What forge-app runs.
pub static EMULATOR: Emulator = Emulator {
    name: NAME,
    version: env!("CARGO_PKG_VERSION"),
    commit: option_env!("EMUFORGE_BUILD_COMMIT"),
    files: &["cci", "iso", "xiso"],
    buttons: &BUTTONS,
    settings: &SETTINGS,
    help: HELP,
    // Never called: a disc image is opened by its path
    load: |_, _| Err("a disc image is opened by its path".into()),
};

/// **The core, as a front end takes it:** what it is, and that it opens a disc image by its path.
/// The desktop's [`main`] and [`android_main`] start the same.
pub static CORE: Core = Core { emulator: &EMULATOR, opens: Opens::Paths(game::Game::open) };

/// What the desktop knows the app by: its id, its icon and its desktop entry (forge-app's
/// `desktop`). A front end can show the icon too.
pub const DESKTOP: forge_app::desktop::App = forge_app::desktop::App {
    id: "xbemu",
    icon: Some(include_bytes!("../../../packaging/linux/xbemu.png")),
    entry: Some(include_str!("../../../packaging/linux/xbemu.desktop")),
};

/// Does all that the desktop app does.
#[cfg(not(target_os = "android"))]
pub fn main() -> std::process::ExitCode {
    forge_app::desktop::set(DESKTOP);
    migrate::settings_once();
    forge_app::standalone::main_with_paths(&EMULATOR, game::Game::open)
}

/// Where Android starts the app (forge-app's NativeActivity). Without the `activity` feature, a
/// front end that has several cores in one library has its own.
#[cfg(all(target_os = "android", feature = "activity"))]
#[allow(unsafe_code, reason = "the activity finds the app by this name")]
#[unsafe(no_mangle)]
fn android_main(app: forge_app::standalone::AndroidApp) {
    forge_app::standalone::android_main_with_paths(&EMULATOR, game::Game::open, app);
}

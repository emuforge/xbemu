//! What the app before forge-app kept, read once into forge-app's files. **Nothing old is
//! changed or deleted:** the old settings are copied aside before the file is written in the new
//! form, and the old slots are linked or copied into the new folder, which is made only once.

use std::fs;
use std::path::Path;
#[cfg(not(target_os = "android"))]
use std::path::PathBuf;

#[cfg(not(target_os = "android"))]
use forge_app::files::default_data_dir;
use forge_app::files::read_bmp;
use forge_app::slots::Slots;

use crate::NAME;

/// How many slots a title has, in the old app and in forge-app.
const SLOTS: usize = 10;

/// Where the old settings are kept, as they were.
// The old app ran on the desktop only.
#[cfg(not(target_os = "android"))]
const OLD_SETTINGS: &str = "settings.before-forge-app.txt";

/// The data folder that forge-app will use: `--data-dir`, or the default, which is where the old
/// app had it too.
// The old app ran on the desktop only.
#[cfg(not(target_os = "android"))]
fn data_dir() -> Option<PathBuf> {
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        let text = arg.to_string_lossy();
        if text == "--" {
            break;
        }
        if let Some(dir) = text.strip_prefix("--data-dir=") {
            return Some(dir.into());
        }
        if text == "--data-dir" {
            return args.next().map(PathBuf::from);
        }
    }
    default_data_dir(NAME)
}

/// **The old settings file, read by its old names once:** when `settings.txt` is in the old
/// form, it is copied aside and written again as forge-app reads it.
// The old app ran on the desktop only.
#[cfg(not(target_os = "android"))]
pub fn settings_once() {
    let Some(dir) = data_dir() else { return };
    let path = dir.join("settings.txt");
    let Ok(text) = fs::read_to_string(&path) else { return };
    let Some(new) = convert(&text) else { return };
    let aside = dir.join(OLD_SETTINGS);
    if aside.exists() || fs::copy(&path, &aside).is_err() {
        return;
    }
    if let Err(e) = fs::write(&path, new) {
        eprintln!("xbemu: the old settings could not be read into the new file: {e}");
    }
}

/// The old settings in forge-app's form, or `None` when they are not in the old form. Only the
/// old app wrote `menu_combo`.
// The old app ran on the desktop only.
#[cfg(not(target_os = "android"))]
fn convert(text: &str) -> Option<String> {
    let values: Vec<(&str, &str)> = text
        .lines()
        .map(|line| line.split('#').next().unwrap_or_default())
        .filter_map(|line| line.split_once('='))
        .map(|(name, value)| (name.trim(), value.trim()))
        .collect();
    if !values.iter().any(|(name, _)| *name == "menu_combo") {
        return None;
    }
    let flag = |value: &str| u8::from(matches!(value, "1" | "true" | "on" | "yes"));
    let mut new = String::new();
    for (name, value) in values {
        let line = match name {
            "fullscreen" | "vsync" | "show_fps" | "widescreen" | "fxaa" | "host_performance" => {
                format!("{name} = {}", flag(value))
            }
            "aspect" => {
                let shape = match value {
                    "wide" => "16:9",
                    "stretch" => "Stretch",
                    // The old 4:3 was the console's own shape for a title in high definition
                    _ => "Console",
                };
                format!("aspect = {shape}")
            }
            "render_scale" | "volume" => format!("{name} = {value}"),
            "anisotropy" => {
                let filter = match value {
                    "2" => "2x",
                    "4" => "4x",
                    "8" => "8x",
                    "16" => "16x",
                    _ => "Game",
                };
                format!("anisotropy = {filter}")
            }
            "fast_disc" => {
                format!("fast_disc = {}", if flag(value) == 1 { "Fast" } else { "Console" })
            }
            "cpu" => {
                let cpu = match value {
                    "kvm" => "KVM",
                    "translator" => "Translator",
                    _ => "Auto",
                };
                format!("cpu = {cpu}")
            }
            // forge-app's mapping does what the menu's combination did
            _ => continue,
        };
        new += &line;
        new.push('\n');
    }
    Some(new)
}

/// **A title's old slots, put into forge-app's once:** when the title has no slots of the new
/// kind yet and has old ones. The old folder is left as it is. Its hard disk files are linked
/// into the new folder where the file system can, and copied where it cannot.
pub fn slots_once(data_dir: &Path, title_id: u32, game: &str) {
    let old = data_dir.join("states").join(format!("{title_id:08x}"));
    let new = data_dir.join("states").join(game);
    if new.exists() || !old.is_dir() {
        return;
    }
    let slots = Slots::new(data_dir, NAME, game);
    let mut moved = 0;
    for slot in 0..SLOTS {
        let state = old.join(format!("slot{slot}.state"));
        let Ok(bytes) = fs::read(&state) else { continue };
        match slot_once(&slots, &old, slot, &bytes) {
            Ok(()) => moved += 1,
            Err(e) => log::warn!(target: "app", "the old slot {slot} was not taken over: {e}"),
        }
    }
    if moved > 0 {
        log::info!(target: "app", "{moved} slot(s) of the app before forge-app taken over from {}", old.display());
    }
}

fn slot_once(slots: &Slots, old: &Path, slot: usize, state: &[u8]) -> Result<(), String> {
    let needs = fs::read_to_string(old.join(format!("slot{slot}.disk"))).unwrap_or_default();
    let needs: Vec<String> =
        needs.lines().map(str::trim).filter(|n| !n.is_empty()).map(str::to_owned).collect();
    let files = slots.files().map_err(|e| e.to_string())?;
    for name in &needs {
        let (from, to) = (old.join("disk").join(name), files.join(name));
        if to.exists() {
            continue;
        }
        if fs::hard_link(&from, &to).is_err() {
            fs::copy(&from, &to).map_err(|e| format!("{}: {e}", from.display()))?;
        }
    }
    let picture = fs::read(old.join(format!("slot{slot}.bmp"))).ok().and_then(|b| read_bmp(&b));
    let (size, rgba) = picture.unwrap_or_default();
    slots.save_with(slot, state, size, &rgba, &needs).map_err(|e| e.to_string())
}

#[cfg(all(test, not(target_os = "android")))]
mod tests {
    use super::*;

    #[test]
    fn the_old_settings_are_read_by_their_old_names() {
        let old = "render_scale = 2\naspect = wide\nwidescreen = true\nfxaa = false\nanisotropy = 8\n\
                   vsync = true\nshow_fps = false\nfullscreen = true\nfast_disc = false\n\
                   host_performance = true\nvolume = 40\ncpu = kvm\nmenu_combo = 0x0000\n";
        let new = convert(old).unwrap();
        assert_eq!(
            new,
            "render_scale = 2\naspect = 16:9\nwidescreen = 1\nfxaa = 0\nanisotropy = 8x\nvsync = 1\n\
             show_fps = 0\nfullscreen = 1\nfast_disc = Console\nhost_performance = 1\nvolume = 40\n\
             cpu = KVM\n"
        );
        assert_eq!(convert(&new), None, "a new file is left alone");
    }
}

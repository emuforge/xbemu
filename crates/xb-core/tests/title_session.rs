//! The whole machine with a real title, when the titles stash has `halo-ce`
//! (`titles/README.md`): booted through the public API with no window, run
//! until the title is flipping frames, stopped and let go on by the front
//! end, and shut down.
//!
//! One test only: a process runs one title at a time.

mod common;

use std::time::Duration;

use xb_core::{CoreState, Settings};

use common::NOTHING;

#[test]
fn halo_boots_flips_frames_stands_still_while_stopped_and_shuts_down() {
    let Some(image) = xb_testkit::title("halo-ce") else { return };
    let data_dir = std::env::temp_dir().join(format!("xb-core-halo-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data_dir);

    let core = common::boot(&image, &data_dir, Settings::default()).expect("the title boots");
    let info = core.info();
    println!("booted '{}' ({:08x}) on {}", info.title, info.title_id, info.cpu_backend);
    assert_eq!(info.title_id, 0x4D53_0004, "titles/halo-ce is not Halo: Combat Evolved");

    // The title's Direct3D comes up and flips at the video mode's rate.
    let mut fps = 0.0;
    for _ in 0..30 {
        let (state, now) = common::run(&core, Duration::from_secs(1), &NOTHING);
        assert_eq!(state, CoreState::Running, "the title stopped");
        fps = now;
        if fps >= 15.0 {
            break;
        }
    }
    println!("frame rate {fps:.1}");
    assert!(fps >= 15.0, "the title never reached a steady frame rate");

    // Stopped by the front end: nothing is flipped.
    core.set_running(false);
    let (_, stopped) = common::run(&core, Duration::from_secs(3), &NOTHING);
    assert_eq!(stopped, 0.0, "frames were flipped while the title was stopped");
    core.set_running(true);
    let (_, again) = common::run(&core, Duration::from_secs(5), &NOTHING);
    assert!(again >= 15.0, "the title did not go on: {again:.1} frames a second");

    // The console's hard disk and EEPROM are where the front end said.
    assert!(data_dir.join("eeprom.bin").is_file());
    assert!(data_dir.join("hdd").is_dir());
    assert!(core.about().starts_with("KVM") || core.about().starts_with("translator"));

    core.shutdown();
    let _ = std::fs::remove_dir_all(&data_dir);
}

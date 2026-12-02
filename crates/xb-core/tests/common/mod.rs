//! What the title tests share: a boot without a window, and a front end's
//! loop that hands the title its controllers and takes its pictures.

#![allow(dead_code, reason = "each test uses some of it")]

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use xb_core::{Core, CoreConfig, CoreState, NullSink, PORTS, PadState, Settings};

/// Boots `image` with its hard disk and caches in `data_dir`, and no sound.
pub fn boot(image: &Path, data_dir: &Path, settings: Settings) -> Result<Core, String> {
    Core::boot(CoreConfig {
        disc: image.to_owned(),
        hdd: data_dir.join("hdd"),
        cache: data_dir.join("cache"),
        settings,
        audio: Arc::new(NullSink::default()),
        pads_connected: 1,
    })
    .map_err(|e| e.0)
}

/// Runs for `time` with these controllers, as a front end does: a step and a
/// picture through memory every 8 ms. It ends early when the title does, and
/// gives how it is, and the frames a second the title showed.
pub fn run(core: &Core, time: Duration, pads: &[PadState; PORTS]) -> (CoreState, f64) {
    let (begin, flips) = (Instant::now(), core.counters().flips);
    let mut pixels = Vec::new();
    loop {
        let state = core.step(pads);
        let _ = core.read_picture(&mut pixels);
        let elapsed = begin.elapsed();
        if state != CoreState::Running || elapsed >= time {
            let shown = core.counters().flips.saturating_sub(flips);
            return (state, shown as f64 / elapsed.as_secs_f64().max(1e-3));
        }
        std::thread::sleep(Duration::from_millis(8));
    }
}

/// Nothing held on any port.
pub const NOTHING: [PadState; PORTS] =
    [PadState { buttons: 0, analog: [0; 8], left_x: 0, left_y: 0, right_x: 0, right_y: 0 }; PORTS];

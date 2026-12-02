//! A title that restarts into another executable, when the titles stash has
//! `chicago-enforcer` (`titles/README.md`).
//!
//! Its `default.xbe` is a launcher that restarts into `ChicagoEnf.xbe` at
//! once (`XLaunchNewImage`). The game then has to draw in the same process.
//! A state of the launcher has to load while the game runs, and the game's
//! while the launcher does: each boots its own executable first. (A process
//! runs one title at a time, so it is one test.)

mod common;

use std::time::{Duration, Instant};

use xb_core::{Core, CoreState, Settings};

/// Chicago Enforcer's title id.
const CHICAGO_ENFORCER: u32 = 0x4B42_0005;

/// Runs until the title showed `flips` more frames.
fn run_for(core: &Core, flips: u64) {
    let (begin, from) = (Instant::now(), core.counters().flips);
    while core.counters().flips < from + flips {
        assert!(begin.elapsed() < Duration::from_secs(60), "the title shows no more frames");
        let (state, _) = common::run(core, Duration::from_millis(8), &common::NOTHING);
        assert_eq!(state, CoreState::Running, "the title stopped");
    }
}

#[test]
fn a_title_restarts_into_its_game_and_the_games_state_loads() {
    let Some(image) = xb_testkit::title("chicago-enforcer") else { return };
    let data_dir = std::env::temp_dir().join(format!("xb-core-restart-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data_dir);
    let core = common::boot(&image, &data_dir, Settings::default()).expect("the title boots");
    assert_eq!(core.info().title_id, CHICAGO_ENFORCER, "another title under the key");

    // At once, as the launcher does not stay for long.
    let launcher = core.save_state().expect("the launcher's state saves");
    assert_eq!(core.counters().restarts, 0, "the launcher was gone before it could be saved");

    run_for(&core, 60);
    assert_eq!(core.counters().restarts, 1, "the launcher, then the game");
    let game = core.save_state().expect("the game's state saves");
    let xbe = |state| xb_core::state_info(state).expect("a state's header").xbe;
    assert!(xbe(&game).to_ascii_lowercase().ends_with("chicagoenf.xbe"), "{}", xbe(&game));
    assert_ne!(xbe(&launcher), xbe(&game));

    run_for(&core, 30);
    core.load_state(&game, None).expect("the game's state loads in the game");
    assert_eq!(core.counters().restarts, 1, "the game runs already");
    run_for(&core, 30);

    core.load_state(&launcher, None).expect("the launcher's state loads in the game");
    assert_eq!(core.counters().restarts, 2, "the launcher is booted");
    core.load_state(&game, None).expect("the game's state loads in the launcher");
    assert_eq!(core.counters().restarts, 3, "the game is booted");
    run_for(&core, 60);

    core.load_state(&launcher, None).expect("the launcher's state loads again");
    run_for(&core, 60);
    assert_eq!(core.counters().restarts, 5, "the launcher went on to its game");

    core.shutdown();
    let _ = std::fs::remove_dir_all(&data_dir);
}

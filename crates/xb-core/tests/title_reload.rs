//! Titles booted one after another in one process, when the titles stash
//! has `fuzion-frenzy`, `halo-ce` and `chicago-enforcer`
//! (`titles/README.md`): Fuzion Frenzy boots and shows pictures, shuts down,
//! boots again and shows pictures; then Halo on the translator (another CPU
//! backend than before, where KVM is usable), and then Chicago Enforcer,
//! whose launcher restarts into its game. Each boot runs on the renderer and
//! the RAM the first one made. While a title runs, no other boots, and a
//! title that has shut down leaves no thread behind.
//!
//! One test only: a process runs one title at a time.

use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use xb_core::{
    Core, CoreConfig, CoreState, CpuBackend, NullSink, PORTS, PadState, Settings, SurfaceProvider,
    VkInstance, VkSurfaceKHR,
};

/// A front end without a window.
struct NoWindow;

impl SurfaceProvider for NoWindow {
    fn instance_extensions(&self) -> Vec<&'static CStr> {
        Vec::new()
    }

    unsafe fn create_surface(&self, _instance: VkInstance) -> Option<VkSurfaceKHR> {
        None
    }
}

const FUZION_FRENZY: u32 = 0x4D53_0002;
const HALO: u32 = 0x4D53_0004;
const CHICAGO_ENFORCER: u32 = 0x4B42_0005;

/// Pictures each boot has to show.
const PICTURES: u64 = 60;

fn boot(image: &Path, data_dir: &Path, cpu: Option<CpuBackend>) -> Result<Core, String> {
    Core::boot(CoreConfig {
        disc: image.to_owned(),
        data_dir: data_dir.to_owned(),
        settings: Some(Settings::default()),
        cpu_override: cpu,
        surface: Arc::new(NoWindow),
        audio: Arc::new(NullSink::default()),
        pads_connected: 1,
    })
    .map_err(|e| e.0)
}

/// Runs until the title has shown `flips` pictures since its boot.
fn shows_pictures(core: &Core, flips: u64) {
    let begin = Instant::now();
    while core.counters().flips < flips {
        let waited = begin.elapsed();
        assert!(
            waited < Duration::from_secs(90),
            "'{}' showed {} pictures in {waited:?}",
            core.info().title,
            core.counters().flips
        );
        let frame = core.frame(640, 480, &[PadState::default(); PORTS]);
        assert_eq!(frame.state, CoreState::Running, "the title stopped");
        std::thread::sleep(Duration::from_millis(8));
    }
}

/// The process's threads by name (Linux), or nothing where that is not
/// known.
fn threads() -> Vec<String> {
    let Ok(tasks) = std::fs::read_dir("/proc/self/task") else { return Vec::new() };
    let mut names: Vec<String> = tasks
        .filter_map(Result::ok)
        .map(|t| std::fs::read_to_string(t.path().join("comm")).unwrap_or_default())
        .map(|name| name.trim().to_owned())
        .collect();
    names.sort();
    names
}

/// Boots `image`, checks its title, sees it show pictures and shuts it
/// down. Returns the threads left after the shutdown.
fn run(
    image: &Path,
    data_dir: &Path,
    title_id: u32,
    cpu: Option<CpuBackend>,
    while_running: impl FnOnce(&Core),
) -> Vec<String> {
    let t0 = Instant::now();
    let core = boot(image, data_dir, cpu).expect("the title boots in this process");
    assert_eq!(core.info().title_id, title_id, "another title under the key");
    let at_boot = core.counters().flips;
    shows_pictures(&core, PICTURES);
    while_running(&core);
    let shown = core.counters().flips;
    println!(
        "'{}' on {}: {at_boot} pictures counted at boot, {shown} after {:.1} s, {} restarts",
        core.info().title,
        core.info().cpu_backend,
        t0.elapsed().as_secs_f64(),
        core.counters().restarts
    );
    core.shutdown();
    assert!(at_boot < PICTURES, "the count at boot is not this boot's: {at_boot}");
    threads()
}

#[test]
fn titles_boot_one_after_another_in_one_process() {
    // Each missing one has its note.
    let titles: Vec<Option<PathBuf>> = ["fuzion-frenzy", "halo-ce", "chicago-enforcer"]
        .into_iter()
        .map(xb_testkit::title)
        .collect();
    let Some(titles) = titles.into_iter().collect::<Option<Vec<_>>>() else { return };
    let (fuzion, halo, chicago) = (&titles[0], &titles[1], &titles[2]);
    let data_dir = std::env::temp_dir().join(format!("xb-core-reload-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data_dir);

    let first = run(fuzion, &data_dir, FUZION_FRENZY, None, |_| {
        let again =
            boot(halo, &data_dir, None).err().expect("a second title boots beside the first");
        assert!(again.contains("already running"), "{again}");
    });
    let second = run(fuzion, &data_dir, FUZION_FRENZY, None, |_| {});
    // The renderer's threads stay for the process; the machine's end with it.
    assert_eq!(first, second, "threads after the first boot, and after the second");
    run(halo, &data_dir, HALO, Some(CpuBackend::Translator), |_| {});
    run(chicago, &data_dir, CHICAGO_ENFORCER, None, |core| {
        assert_eq!(core.counters().restarts, 1, "the launcher, then the game");
    });

    xb_core::before_exit();
    let after = boot(fuzion, &data_dir, None).err().expect("a boot after before_exit");
    assert!(after.contains("new process"), "{after}");
    let _ = std::fs::remove_dir_all(&data_dir);
}

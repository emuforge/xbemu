//! One title running without a window.
#![cfg_attr(not(unix), allow(dead_code))]

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU16, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use forge_lab::command::{Command, LONGEST_MS};
use forge_lab::data;
use forge_lab::picture::{Control, Print, Screen};
use forge_lab::report::Outcome;
use forge_lab::route::{Recorder, Route, STAYS_MS, Step};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use xb_core::pad::{analog, button};
use xb_core::{
    AudioSink, Core, CoreConfig, CoreState, CpuBackend, DrainSignal, NullSink, PORTS, PadState,
    Settings, StreamSpec,
};

use crate::picture;
use crate::record::Record;

/// Pictures further apart than this are different scenes.
const NEW_SCENE: f64 = 12.0;
/// Pictures closer than this are the same, for `settle` and static-tail tracking.
const STILL: f64 = 2.5;
/// The most pictures of scenes a sweep collects before pruning to `SHOWN`.
const SCENES_KEPT: usize = 24;
/// Runs of each input in a proof, after one that does not count: the first
/// after a savestate is made can differ from all later ones.
const PROOF_RUNS: usize = 3;
/// How often a sweep writes an atomic checkpoint of `sweep.json`.
const CHECKPOINT_EVERY: Duration = Duration::from_secs(5);

/// Pictures a screen is learned from, and the time between them.
const SAMPLES: u32 = 8;
const SAMPLE_EVERY: Duration = Duration::from_millis(400);

/// Audio sink that paces the APU identically to [`NullSink`] while recording
/// the peak output amplitude and pushed frame count for sweep diagnostics.
struct PeakSink {
    inner: NullSink,
    peak: AtomicU16,
    frames: AtomicU64,
    channels: AtomicU16,
}

impl PeakSink {
    fn new() -> Self {
        Self {
            inner: NullSink::default(),
            peak: AtomicU16::new(0),
            frames: AtomicU64::new(0),
            channels: AtomicU16::new(2),
        }
    }

    fn peak(&self) -> u16 {
        self.peak.load(Ordering::Relaxed)
    }

    fn frames(&self) -> u64 {
        self.frames.load(Ordering::Relaxed)
    }
}

impl AudioSink for PeakSink {
    fn open(&self, spec: &StreamSpec, drained: DrainSignal) -> Result<usize, String> {
        self.channels.store(spec.channels.count().max(1) as u16, Ordering::Relaxed);
        self.inner.open(spec, drained)
    }

    fn push(&self, samples: &[i16]) {
        let mut local_peak = 0u16;
        for &s in samples {
            local_peak = local_peak.max(s.unsigned_abs());
        }
        if local_peak > 0 {
            self.peak.fetch_max(local_peak, Ordering::Relaxed);
        }
        let ch = u64::from(self.channels.load(Ordering::Relaxed)).max(1);
        self.frames.fetch_add(samples.len() as u64 / ch, Ordering::Relaxed);
        self.inner.push(samples);
    }

    fn queued_frames(&self) -> usize {
        self.inner.queued_frames()
    }

    fn largest_period_frames(&self) -> usize {
        self.inner.largest_period_frames()
    }

    fn set_paused(&self, paused: bool) {
        self.inner.set_paused(paused);
    }
}

/// What replaying a route found.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Replay {
    /// The screens reached, with when each was, in seconds.
    pub reached: Vec<(String, f64)>,
    /// The screens the route has.
    pub screens: usize,
    /// How the title did when left alone at the route's end; nothing if the
    /// end was not reached.
    pub idle: Option<Idle>,
}

/// A title left alone.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Idle {
    /// For how long, in seconds.
    pub seconds: f64,
    /// Seconds in which it showed no frame.
    pub stalled: u32,
    /// Frames shown in each second.
    pub frames: Vec<u64>,
    /// Host time of the guest CPU's thread a frame, in milliseconds.
    pub cpu_ms_a_frame: Option<f64>,
    /// Whether it shows a picture afterwards.
    pub picture: bool,
    /// Whether it still shows the route's last screen afterwards. A title
    /// that goes on by itself rightly does not.
    pub same_screen: bool,
}

/// A `log` backend that writes a session's log to a file.
struct FileLog {
    file: Mutex<File>,
    start: Instant,
}

impl log::Log for FileLog {
    /// The emulator's records, and what its libraries have at INFO and over.
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        const OWN: [&str; 10] =
            ["disc", "fs", "cpu", "mem", "kernel", "usb", "dev", "gpu", "apu", "core"];
        let own = OWN.contains(&metadata.target()) || metadata.target().starts_with("xb");
        own || metadata.level() <= log::Level::Info
    }

    fn log(&self, record: &log::Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let seconds = self.start.elapsed().as_secs_f64();
        let line =
            format!("[{seconds:9.3}] {} {}: {}\n", record.level(), record.target(), record.args());
        if let Ok(mut file) = self.file.lock() {
            let _ = file.write_all(line.as_bytes());
        }
    }

    fn flush(&self) {}
}

/// A running title, its folder and its record.
pub struct Session {
    core: Core,
    audio: Arc<PeakSink>,
    folder: PathBuf,
    state: CoreState,
    ran: Duration,
    /// What is known of the session so far.
    pub record: Record,
    scenes: Vec<Print>,
    scene_files: Vec<PathBuf>,
    last_print: Option<Print>,
    static_since: Option<f64>,
    /// The title's picture as it was read last, and the window's picture made of it.
    frame: Vec<u8>,
    window: Vec<u8>,
    recorder: Recorder,
    /// The route as it was at each savestate.
    recorded: BTreeMap<String, Recorder>,
}

impl Session {
    /// Boots `disc`. The console's hard disk is in `folder/data`, so a title
    /// finds what an earlier session saved there. `cpu` is the CPU backend.
    ///
    /// # Errors
    /// The record, saying why the title did not boot.
    pub fn boot(
        disc: &Path,
        mut record: Record,
        folder: &Path,
        data: &str,
        cpu: CpuBackend,
    ) -> Result<Self, Box<Record>> {
        let log = format!("{}.log", Record::file(record.method).trim_end_matches(".json"));
        if let Ok(file) = File::create(folder.join(log)) {
            let logger = FileLog { file: Mutex::new(file), start: Instant::now() };
            if log::set_logger(Box::leak(Box::new(logger))).is_ok() {
                // What stopped a title is in the details.
                log::set_max_level(log::LevelFilter::Debug);
            }
        }
        // Sessions run side by side: none asks for the host's performance
        // profile. Loading is not what is looked at, so it is fast.
        let settings =
            Settings { host_performance: false, fast_disc: true, cpu, ..Settings::default() };
        let audio = Arc::new(PeakSink::new());
        let config = CoreConfig {
            disc: disc.to_owned(),
            hdd: folder.join(data).join("hdd"),
            cache: folder.join(data).join("cache"),
            settings,
            audio: audio.clone(),
            pads_connected: 1,
        };
        match Core::boot(config) {
            Ok(core) => {
                record.backend = core.info().cpu_backend;
                record.outcome = Outcome::Running;
                Ok(Self {
                    core,
                    audio,
                    folder: folder.to_owned(),
                    state: CoreState::Running,
                    ran: Duration::ZERO,
                    record,
                    scenes: Vec::new(),
                    scene_files: Vec::new(),
                    last_print: None,
                    static_since: None,
                    frame: Vec::new(),
                    window: Vec::new(),
                    recorder: Recorder::default(),
                    recorded: BTreeMap::new(),
                })
            }
            Err(e) => {
                record.outcome = Outcome::BootError;
                record.why = e.0;
                Err(Box::new(record))
            }
        }
    }

    /// Whether the title is still running.
    #[must_use]
    pub fn running(&self) -> bool {
        self.state == CoreState::Running
    }

    /// Stops the title, or lets it go on.
    pub fn pause(&self, paused: bool) {
        self.core.set_running(!paused);
    }

    /// Current live counters from `xb-core`.
    #[must_use]
    pub fn counters(&self) -> xb_core::Counters {
        self.core.counters()
    }

    /// Loads a savestate file directly, using `store` for deduplicated cache
    /// files when provided.
    ///
    /// # Errors
    /// Reading the file or loading the state into the core failed.
    pub fn load_state_file(&mut self, path: &Path, store: Option<&Path>) -> Result<(), String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        self.core.load_state(&bytes, store)
    }

    /// Runs for `time` with `pad` on port 1 (public helper for profiling).
    pub fn run_window(&mut self, time: Duration, pad: PadState) -> bool {
        self.run(time, pad)
    }

    /// Runs for `time` with `pad` on port 1. False once the title has ended.
    fn run(&mut self, time: Duration, pad: PadState) -> bool {
        let mut pads = [PadState::default(); PORTS];
        pads[0] = pad;
        let start = Instant::now();
        while self.running() && start.elapsed() < time {
            self.state = self.core.step(&pads);
            std::thread::sleep(Duration::from_millis(8));
        }
        self.ran += start.elapsed();
        self.running()
    }

    /// Reads the title's picture now into the window's picture
    /// ([`picture::window`]). False if it has shown none yet.
    fn read(&mut self) -> bool {
        if !self.running() {
            return false;
        }
        match self.core.read_picture_now(&mut self.frame) {
            Ok(Some(size)) => {
                picture::window(&self.frame, size, &mut self.window);
                true
            }
            Ok(None) => false,
            Err(why) => {
                log::warn!(target: "core", "no picture: {why}");
                false
            }
        }
    }

    /// Writes the title's picture now to `path`, as a JPEG or a BMP. False
    /// if there is none.
    fn take(&mut self, path: &Path) -> bool {
        let _ = std::fs::remove_file(path);
        if !self.read() {
            return false;
        }
        match picture::write(path, &self.window) {
            Ok(()) => true,
            Err(why) => {
                log::warn!(target: "core", "{}: {why}", path.display());
                false
            }
        }
    }

    /// The print of the title's picture now. Notes the first and last that are
    /// not blank, tracks trailing static duration, and saves new scenes.
    fn look(&mut self, keep: bool) -> Option<Print> {
        if !self.read() {
            return None;
        }
        let small = picture::shrink(&self.window, picture::WINDOW, (32, 24));
        let print = Print::from_rgba(32, 24, &small)?;
        let now = self.ran.as_secs_f64();
        let moved = self.last_print.as_ref().is_none_or(|l| l.distance(&print) > STILL);
        if moved {
            self.static_since = Some(now);
        }
        self.last_print = Some(print.clone());

        if !print.is_blank() {
            self.record.first_picture.get_or_insert(now);
            self.record.last_picture = Some(now);
            if self.scenes.iter().all(|s| s.distance(&print) > NEW_SCENE) {
                if keep && self.scene_files.len() < SCENES_KEPT {
                    let path = self.folder.join(format!("scene{:02}.jpg", self.scene_files.len()));
                    if self.take(&path) {
                        self.scene_files.push(path);
                    }
                }
                self.scenes.push(print.clone());
            }
        }
        Some(print)
    }

    /// Runs the title for `time` with nobody looking:
    /// - First half after `first_picture + 4s`: Start and A in turn to get past
    ///   title screens and menus.
    /// - Second half: directional hold (`lsright` + `right`) and A without Start
    ///   so in-game titles are not paused.
    ///
    /// Persists atomic `sweep.json` checkpoints periodically so hangs/crashes
    /// retain partial progress, and prunes scene pictures down to `SHOWN` (2).
    pub fn sweep(&mut self, time: Duration) {
        let start = Instant::now();
        let half = time / 2;
        let mut last_checkpoint = Instant::now();
        let mut menu_presses = ["start", "a"].into_iter().cycle();
        let mut play_phase = 0usize;

        while start.elapsed() < time && self.run(Duration::from_millis(1500), PadState::default()) {
            self.look(true);
            let shown = self.record.first_picture.unwrap_or(f64::MAX);
            if self.ran.as_secs_f64() > shown + 4.0 {
                if start.elapsed() < half {
                    if let Some(pad) = menu_presses.next().and_then(|b| pad_of(&[b])) {
                        self.run(Duration::from_millis(150), pad);
                    }
                } else {
                    let (hold, pad) = if play_phase.is_multiple_of(2) {
                        (Duration::from_millis(300), pad_of(&["lsright", "right"]))
                    } else {
                        (Duration::from_millis(150), pad_of(&["a"]))
                    };
                    play_phase += 1;
                    if let Some(pad) = pad {
                        self.run(hold, pad);
                    }
                }
            }
            if last_checkpoint.elapsed() >= CHECKPOINT_EVERY {
                last_checkpoint = Instant::now();
                let folder = self.folder.clone();
                let _ = self.record().write(&folder);
            }
        }
        let final_print = self.look(true);
        self.record.went_black =
            self.record.first_picture.is_some() && final_print.is_none_or(|p| p.is_blank());
        self.take(&self.folder.join("last.jpg"));
        self.prune_scenes();
    }

    /// Prunes temporary `sceneNN.jpg` captures down to the `SHOWN` (2) chosen
    /// by `forge_lab::data::chosen`, renumbered `scene00.jpg..`.
    fn prune_scenes(&mut self) {
        if self.scene_files.len() <= data::SHOWN {
            return;
        }
        let chosen = data::chosen(self.scene_files.len());
        let mut kept = Vec::new();
        for (idx, path) in self.scene_files.iter().enumerate() {
            if chosen.contains(&idx) {
                kept.push(path.clone());
            } else {
                let _ = std::fs::remove_file(path);
            }
        }
        for (new_idx, old_path) in kept.into_iter().enumerate() {
            let target = self.folder.join(format!("scene{new_idx:02}.jpg"));
            if old_path != target {
                let _ = std::fs::rename(&old_path, &target);
            }
        }
    }

    /// Does one command; the answer is for whoever sent it.
    pub fn execute(&mut self, command: &Command) -> Value {
        let ms = Duration::from_millis;
        match command {
            Command::Press { buttons, hold_ms, run_ms } => match pad_of(buttons) {
                Some(pad) => {
                    self.recorder.press(buttons, *hold_ms, *run_ms);
                    self.run(ms(*hold_ms), pad);
                    json!({"ok": self.run(ms(*run_ms), PadState::default())})
                }
                None => json!({"error": format!("unknown button in {buttons:?}")}),
            },
            Command::Wait(time) => {
                self.recorder.wait(*time);
                json!({"ok": self.run(ms(*time), PadState::default())})
            }
            Command::Mark(name) => match self.learn() {
                Ok(screen) => {
                    self.recorder.mark(name, screen);
                    json!({"ok": true})
                }
                Err(e) => json!({"error": e}),
            },
            Command::Settle { max_ms, still_ms } => {
                let before = self.ran;
                let result = self.settle(ms(*max_ms), ms(*still_ms));
                let took = (self.ran - before).as_millis();
                self.recorder.wait(u64::try_from(took).unwrap_or(*max_ms).min(LONGEST_MS));
                result
            }
            Command::Save(name) => {
                let saved = self.core.save_state().and_then(|bytes| {
                    std::fs::write(self.state_file(name), bytes).map_err(|e| e.to_string())
                });
                if saved.is_ok() {
                    self.recorded.insert(name.clone(), self.recorder.clone());
                }
                saved.map_or_else(|e| json!({"error": e}), |()| json!({"ok": true}))
            }
            Command::Load(name) => {
                let files = self.folder.join("files");
                let store = files.is_dir().then_some(files.as_path());
                let loaded = std::fs::read(self.state_file(name))
                    .map_err(|e| e.to_string())
                    .and_then(|bytes| self.core.load_state(&bytes, store));
                if loaded.is_ok() {
                    // The route goes back too. A state of another session
                    // was reached in a way that is not known.
                    self.recorder = self.recorded.get(name).cloned().unwrap_or_default();
                }
                loaded.map_or_else(|e| json!({"error": e}), |()| json!({"ok": true}))
            }
            Command::Prove(time) => match self.prove(ms(*time)) {
                Ok(control) => json!({"proven": control.proven(), "measured": control}),
                Err(e) => json!({"error": e}),
            },
            Command::Quit => json!({"ok": true}),
        }
    }

    fn state_file(&self, name: &str) -> PathBuf {
        self.folder.join(format!("{name}.state"))
    }

    fn settle(&mut self, max: Duration, still: Duration) -> Value {
        let start = Instant::now();
        let mut since = Instant::now();
        let mut last: Option<Print> = None;
        while start.elapsed() < max && self.run(Duration::from_millis(250), PadState::default()) {
            let Some(print) = self.look(false) else { continue };
            let moved = last.as_ref().is_none_or(|l| l.distance(&print) > STILL);
            if moved || print.is_blank() {
                since = Instant::now();
            } else if since.elapsed() >= still {
                return json!({"settled": true});
            }
            last = Some(print);
        }
        json!({"settled": false})
    }

    /// Runs the title from this moment several times, with no input, held
    /// left and held right, and compares the pictures. The title is put
    /// back to this moment. A later proof replaces an earlier one only if
    /// it is one.
    fn prove(&mut self, time: Duration) -> Result<Control, String> {
        let here = self.core.save_state()?;
        let from_here = |session: &mut Self, held: &str| -> Result<Print, String> {
            session.core.load_state(&here, None)?;
            session.run(time, pad_of(&[held]).unwrap_or_default());
            session.look(false).ok_or_else(|| "no picture".to_owned())
        };
        from_here(self, "none")?;
        let mut runs = [const { Vec::new() }; 3];
        for (prints, held) in runs.iter_mut().zip(["none", "lsleft", "lsright"]) {
            for _ in 0..PROOF_RUNS {
                prints.push(from_here(self, held)?);
            }
        }
        self.core.load_state(&here, None)?;
        let control = Control::measure(&runs[0], &runs[1], &runs[2]).ok_or("too few runs")?;
        if control.proven() || !self.record.control.is_some_and(|c| c.proven()) {
            self.record.control = Some(control);
            if control.proven() {
                self.record.directions = true;
            }
        }
        Ok(control)
    }

    /// Learns the screen shown now.
    fn learn(&mut self) -> Result<Screen, String> {
        let mut samples = Vec::new();
        for _ in 0..SAMPLES {
            samples.push(self.look(false).ok_or("no picture")?);
            self.run(SAMPLE_EVERY, PadState::default());
        }
        Screen::learn(&samples)
    }

    /// The route to the last screen marked.
    #[must_use]
    pub fn route(&self) -> Option<Route> {
        self.recorder.route(&self.record.id, &self.record.release)
    }

    /// Follows a route, then leaves the title alone for `idle`.
    ///
    /// # Errors
    /// The route names a button there is not.
    pub fn replay(&mut self, route: &Route, idle: Duration) -> Result<Replay, String> {
        let mut replay =
            Replay { reached: Vec::new(), screens: route.screens().count(), idle: None };
        let mut last = None;
        for step in &route.steps {
            let arrived = match step {
                Step::Wait { ms } => self.run(Duration::from_millis(*ms), PadState::default()),
                Step::Press { buttons, hold_ms } => {
                    let pad = pad_of(buttons).ok_or("the route names an unknown button")?;
                    self.run(Duration::from_millis(*hold_ms), pad)
                }
                Step::Screen { name, screen, within_ms } => {
                    let until = self.ran + Duration::from_millis(*within_ms);
                    let mut shown = false;
                    let mut since = None;
                    while !shown && self.running() && self.ran < until {
                        let here = self.look(false).is_some_and(|print| screen.shows(&print));
                        since = if here { since.or(Some(self.ran)) } else { None };
                        shown = since
                            .is_some_and(|at| self.ran - at >= Duration::from_millis(STAYS_MS));
                        self.run(Duration::from_millis(200), PadState::default());
                    }
                    if shown {
                        replay.reached.push((name.clone(), self.ran.as_secs_f64()));
                        self.take(&self.folder.join(format!("at-{name}.jpg")));
                        last = Some(screen);
                    }
                    shown
                }
            };
            if !arrived {
                self.take(&self.folder.join("stopped.jpg"));
                return Ok(replay);
            }
        }
        replay.idle = Some(self.idle(idle, last));
        self.take(&self.folder.join("after-idle.jpg"));
        Ok(replay)
    }

    /// Leaves the title alone and counts its frames. No picture is taken
    /// meanwhile, as that takes time of its own.
    fn idle(&mut self, time: Duration, screen: Option<&Screen>) -> Idle {
        let (start, before) = (self.ran, self.core.counters());
        let (mut frames, mut flips) = (Vec::new(), before.flips);
        while self.ran - start < time && self.run(Duration::from_secs(1), PadState::default()) {
            let now = self.core.counters().flips;
            frames.push(now.saturating_sub(flips));
            flips = now;
        }
        let shown: u64 = frames.iter().sum();
        let cpu = self.core.counters().guest_cpu_ns.saturating_sub(before.guest_cpu_ns);
        let seconds = (self.ran - start).as_secs_f64();
        let print = self.look(false);
        Idle {
            seconds,
            stalled: u32::try_from(frames.iter().filter(|n| **n == 0).count()).unwrap_or(u32::MAX),
            frames,
            cpu_ms_a_frame: (shown > 0).then(|| cpu as f64 / 1e6 / shown as f64),
            picture: print.as_ref().is_some_and(|p| !p.is_blank()),
            same_screen: print.is_some_and(|p| screen.is_some_and(|s| s.shows(&p))),
        }
    }

    /// Takes the picture an agent looks at.
    pub fn view(&mut self) -> Option<PathBuf> {
        self.look(false);
        let path = self.folder.join("view.jpg");
        self.take(&path).then_some(path)
    }

    /// The record as the session stands, with refreshed telemetry counters.
    pub fn record(&mut self) -> &Record {
        let (outcome, why) = match &self.state {
            CoreState::Running => (Outcome::Running, String::new()),
            CoreState::Relaunched(path) => (Outcome::Relaunched, path.clone()),
            CoreState::Fatal(why) => (Outcome::Fatal, why.clone()),
            CoreState::Exited => (Outcome::Exited, String::new()),
        };
        let seconds = self.ran.as_secs_f64();
        let counters = self.core.counters();
        let draws = self.core.draw_stats();
        self.record.outcome = outcome;
        self.record.why = why;
        self.record.seconds = seconds;
        self.record.scenes = u32::try_from(self.scenes.len()).unwrap_or(u32::MAX);
        self.record.audio_peak = Some(self.audio.peak());
        self.record.audio_frames = Some(self.audio.frames());
        self.record.flips = Some(counters.flips);
        self.record.draws = Some(draws.draws);
        self.record.draws_joined = Some(draws.joined);
        self.record.restarts = Some(counters.restarts);
        if seconds > 0.05 {
            let cpu_pct = (counters.guest_cpu_ns as f64 / 1e9 / seconds) * 100.0;
            let fps = counters.flips as f64 / seconds;
            self.record.guest_cpu_pct = Some((cpu_pct * 10.0).round() / 10.0);
            self.record.avg_fps = Some((fps * 10.0).round() / 10.0);
        }
        if let Some(since) = self.static_since {
            let tail = (seconds - since).max(0.0);
            self.record.tail_static_seconds = Some((tail * 10.0).round() / 10.0);
        }
        &self.record
    }

    /// Stops the machine.
    pub fn shutdown(self) {
        self.core.shutdown();
    }
}

/// The pad with these buttons held; `None` if one is unknown. The names are
/// `XBEMU_SCRIPT`'s, and `ls` or `rs` with a direction for the sticks.
pub(crate) fn pad_of<S: AsRef<str>>(buttons: &[S]) -> Option<PadState> {
    let mut pad = PadState::default();
    for name in buttons {
        match name.as_ref() {
            "none" => {}
            "a" => pad.analog[analog::A] = 0xFF,
            "b" => pad.analog[analog::B] = 0xFF,
            "x" => pad.analog[analog::X] = 0xFF,
            "y" => pad.analog[analog::Y] = 0xFF,
            "black" => pad.analog[analog::BLACK] = 0xFF,
            "white" => pad.analog[analog::WHITE] = 0xFF,
            "lt" => pad.analog[analog::LEFT_TRIGGER] = 0xFF,
            "rt" => pad.analog[analog::RIGHT_TRIGGER] = 0xFF,
            "start" => pad.buttons |= button::START,
            "back" => pad.buttons |= button::BACK,
            "up" => pad.buttons |= button::DPAD_UP,
            "down" => pad.buttons |= button::DPAD_DOWN,
            "left" => pad.buttons |= button::DPAD_LEFT,
            "right" => pad.buttons |= button::DPAD_RIGHT,
            "lthumb" => pad.buttons |= button::LEFT_THUMB,
            "rthumb" => pad.buttons |= button::RIGHT_THUMB,
            "lsleft" => pad.left_x = i16::MIN,
            "lsright" => pad.left_x = i16::MAX,
            "lsup" => pad.left_y = i16::MAX,
            "lsdown" => pad.left_y = i16::MIN,
            "rsleft" => pad.right_x = i16::MIN,
            "rsright" => pad.right_x = i16::MAX,
            "rsup" => pad.right_y = i16::MAX,
            "rsdown" => pad.right_y = i16::MIN,
            _ => return None,
        }
    }
    Some(pad)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buttons_are_held_together_and_an_unknown_one_is_refused() {
        let pad = pad_of(&["a", "up", "lsleft"]).unwrap();
        assert!(pad.analog_down(analog::A) && pad.all_down(button::DPAD_UP) && pad.left_x < 0);
        assert_eq!(pad_of::<&str>(&[]), Some(PadState::default()));
        assert_eq!(pad_of(&["a", "jump"]), None);
    }

    #[test]
    fn peak_sink_tracks_maximum_sample_amplitude_and_frame_count() {
        let sink = PeakSink::new();
        sink.push(&[0, 0, -100, 250, i16::MIN, 50]);
        assert_eq!(sink.peak(), 32768);
        assert_eq!(sink.frames(), 3);
    }
}

//! The machine: boots a title from a disc image and runs it. This is the one
//! API a front end uses; the standalone app (on forge-app), the lab and a
//! libretro core are thin layers over [`Core`].
//!
//! A front end gives the core a disc image, the folders of the console's hard
//! disk and of the renderer's caches, its settings, and where its sound goes
//! ([`AudioSink`]). The console then runs by itself, on threads of its own.
//! The front end hands it the controllers ([`Core::step`], which never
//! waits), stops it and lets it go on ([`Core::set_running`]), and takes its
//! pictures when the renderer says that there is a new one
//! ([`Core::set_frame_waker`]):
//!
//! ```text
//! let core = Core::boot(config)?;
//! core.set_frame_waker(wake_my_thread);
//! loop {                                    // woken by a picture, or by a timer
//!     match core.step(&pads) { CoreState::Running => {}, _ => break }
//!     core.shared_picture()? or core.read_picture(&mut pixels)?
//! }
//! core.shutdown();
//! ```
//!
//! A picture is shared with the front end's GPU without a copy
//! ([`Core::shared_picture`]), or read into memory ([`Core::read_picture`],
//! and [`Core::read_picture_now`] for a front end that looks now and then).
//! The menu, the window, slots and screenshots are the front end's.
//!
//! Inside, [`Core::boot`] starts the guest-CPU thread, which builds the
//! machine (`guest`): the CPU backend, the kernel, the GPU, the APU and the
//! register-level devices, joined by the bus and the platform (`bus`) and by
//! the state all threads share (`machine`). `README.md` has the invariants
//! and the order of boot, pause and shutdown.
//!
//! Titles boot one after another in a process: [`Core::shutdown`] and
//! [`Core::boot`] again, of the same disc or another. The renderer and the
//! guest RAM are made by the first boot and kept for the next (`process`);
//! [`before_exit`] stops the renderer at the end.
//!
//! `unsafe` is allowed in this crate: it hands the RAM mapping to the
//! vendored C behind `xb-gpu` and `xb-apu` and reads two host clocks.

mod bus;
mod disc_info;
mod guest;
mod host;
mod machine;
mod pacing;
mod power;
mod process;
mod script;
mod state;

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use xb_devices::PadPorts;
use xb_gpu::Gpu;

pub use disc_info::{DiscInfo, disc_info};
pub use process::before_exit;
pub use state::{StateInfo, info as state_info};
pub use xb_apu::{
    AudioSink, Channels, DrainSignal, NullSink, RingSink, RingSource, SAMPLE_RATE, StreamSpec,
    ring_sink,
};
#[cfg(target_os = "android")]
pub use xb_gpu::AhbPicture;
#[cfg(target_os = "macos")]
pub use xb_gpu::GpuPicture;
#[cfg(unix)]
pub use xb_gpu::{DmabufFrame, Shared as SharedPictures, SharedBuffer};
pub use xb_gpu::{DrawStats, SharedPicture};
pub use xb_types::pad::{self, PORTS, PadState, Rumble};
pub use xb_types::settings::{AvPack, CpuBackend, GameRegion, Settings};

use machine::{Phase, Shared, lock};
use script::Script;

/// The environment variable holding a scripted session (see `script.rs` and
/// `docs/development.md`).
const SCRIPT_ENV: &str = "XBEMU_SCRIPT";

/// The scripted session is the process's first boot's: a title booted after
/// it (the menu's Reset) runs without one, so a script that resets does not
/// start over.
static SCRIPT_TAKEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How long a pause request waits for the guest CPU to stop.
const PAUSE_WAIT: Duration = Duration::from_secs(2);

/// How often the statistics line is logged.
const STATS_EVERY: Duration = Duration::from_secs(5);

/// What a front end gives the core to boot a title.
pub struct CoreConfig {
    /// The disc image to boot (`.cci`, `.iso`).
    pub disc: PathBuf,
    /// The console's hard disk, for all titles: each title's saved games are
    /// in it, and the EEPROM beside it. Made if missing.
    pub hdd: PathBuf,
    /// The renderer's shader caches. Made if missing.
    pub cache: PathBuf,
    /// The settings to boot with. The front end keeps them: the core writes
    /// no file of them.
    pub settings: Settings,
    /// Receives the console's audio.
    pub audio: Arc<dyn AudioSink>,
    /// Which controller ports have a pad plugged in at boot (bit n: port n).
    pub pads_connected: u8,
}

/// Why a boot failed, in words for the user.
#[derive(Debug)]
pub struct BootError(pub String);

impl std::fmt::Display for BootError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BootError {}

/// What the machine is doing, as of the last [`Core::step`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreState {
    /// The title is running (or stopped by the front end).
    Running,
    /// The title ended on its own (returned to the dashboard, rebooted).
    Exited,
    /// The title did nothing but restart, over and over, last into this
    /// guest path: the session is over. Other restarts go on by themselves
    /// ([`Counters::restarts`]).
    Relaunched(String),
    /// The title cannot continue; the text says why.
    Fatal(String),
}

/// Facts about the running session, for a window title or a log line.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SessionInfo {
    /// The title's name from its executable.
    pub title: String,
    /// The title's id.
    pub title_id: u32,
    /// The CPU backend in use (`"kvm"`, `"x64"`).
    pub cpu_backend: String,
}

/// Running totals, to measure a stretch of a session by their difference. A
/// savestate that is loaded can put the title's own count back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// Frames the title showed.
    pub flips: u64,
    /// Host time the guest CPU's thread has run, nanoseconds.
    pub guest_cpu_ns: u64,
    /// Times the title restarted into an executable, its own or another.
    pub restarts: u32,
}

/// Counter values at the last statistics line.
#[derive(Clone, Copy, Default)]
struct StatsMark {
    traps: u64,
    exits: u64,
    mmio: u64,
    faults: u64,
    raised: u64,
    flips: u64,
    presents: u64,
    audio_frames: u64,
    first_writes: u64,
    stale: u64,
    apu_acks: u64,
    mailbox_waits: u64,
    usb: u64,
    guest_cpu_ns: u64,
    draws: DrawStats,
    uneven: u64,
}

/// The front end's side: the settings, pause, the pacing and the statistics.
struct Front {
    settings: Settings,
    paused: bool,
    /// A fatal or final condition, once seen: reported from then on.
    ended: Option<CoreState>,
    /// When the first step came, which the script counts from.
    first_step: Option<Instant>,
    script: Script,
    /// Whether the frame-latency hold is taken, judged each second from
    /// the flips and vblanks since `pace_at`.
    pace: pacing::HoldPolicy,
    pace_at: Instant,
    pace_mark: (u64, u64),
    stats_at: Instant,
    stats: StatsMark,
    /// Pictures the front end took.
    pictures: u64,
    shown: bool,
}

/// A booted console.
pub struct Core {
    shared: Arc<Shared>,
    pads: PadPorts,
    title: String,
    title_id: u32,
    cpu_backend: &'static str,
    /// The widescreen flag the console booted with (the setting then).
    console_widescreen: bool,
    guest: Mutex<Option<JoinHandle<()>>>,
    /// This boot's hold on what the process keeps between boots; let go of
    /// at shutdown (`process`).
    claim: Mutex<Option<process::Claim>>,
    /// The renderer's count of pictures shown when this boot began: it
    /// counts for the whole process.
    flips_base: u64,
    booted_at: Instant,
    front: Mutex<Front>,
    /// The hold on the host's performance profile (the setting).
    power: power::Power,
}

/// What the menu says of the picture the title draws: its own shape, as its
/// Direct3D presentation flags gave it, against the widescreen flag the
/// console had when it booted. No title says in advance whether it has a
/// 16:9 mode; one that was told the console is widescreen and still draws
/// 4:3 has none (or keeps its own option for it).
const fn picture_note(title_wide: Option<bool>, console_wide: bool) -> &'static str {
    match (title_wide, console_wide) {
        (Some(true), _) => "draws 16:9",
        (Some(false), true) => "draws 4:3, ignores widescreen",
        (Some(false), false) => "draws 4:3",
        (None, _) => "",
    }
}

impl Core {
    /// Boots the disc image: opens it, loads the title, chooses the CPU
    /// backend, starts the devices and the guest. Returns once the guest is
    /// running.
    ///
    /// One title runs at a time in a process; after [`Core::shutdown`]
    /// another boots, or the same again, on the renderer and RAM the first
    /// boot made.
    ///
    /// # Errors
    /// The image cannot be read, has no bootable executable, or the host
    /// lacks something the core needs (a Vulkan device, a CPU backend).
    /// Another `Core` is running in this process; or this process's renderer
    /// cannot take this title: it stopped ([`before_exit`], a lost device), or
    /// the title needs another amount of RAM than the first one booted.
    /// Those boot in a new process.
    pub fn boot(config: CoreConfig) -> Result<Self, BootError> {
        let err = |what: &str, e: &dyn std::fmt::Display| BootError(format!("{what}: {e}"));
        // The machine's threads ask the host for their class as they start;
        // this one is the front end's.
        host::install();
        xb_types::thread::pacing();
        for dir in [&config.hdd, &config.cache] {
            std::fs::create_dir_all(dir)
                .map_err(|e| err(&format!("cannot create {}", dir.display()), &e))?;
        }
        log::debug!(target: "core", "hard disk {}, caches {}", config.hdd.display(), config.cache.display());
        let settings = config.settings;

        let disc = xb_formats::disc::open(&config.disc)
            .map_err(|e| err(&format!("cannot open {}", config.disc.display()), &e))?;
        log::debug!(target: "core", "disc {} ({:?})", config.disc.display(), disc.kind);
        let ram_size = xb_kernel::ram_size_for(Some(&disc.source));
        // Let go of (dropped) on every way out below, after the guest CPU
        // thread has ended.
        let (claim, ram) = process::claim(ram_size).map_err(BootError)?;

        let pads = PadPorts::new(config.pads_connected);
        let build = guest::Build {
            disc: disc.source,
            ram,
            settings: settings.clone(),
            hdd_root: config.hdd,
            cache_dir: config.cache,
            audio: config.audio,
            pads: pads.clone(),
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("guest-cpu".into())
            .spawn(move || {
                xb_types::thread::pacing();
                guest::thread_main(build, &tx);
            })
            .map_err(|e| err("cannot start the guest CPU thread", &e))?;
        let booted = match rx.recv() {
            Ok(Ok(booted)) => booted,
            Ok(Err(why)) => {
                let _ = thread.join();
                log::error!(target: "core", "boot failed: {why}");
                return Err(BootError(why));
            }
            Err(_) => {
                let _ = thread.join();
                return Err(BootError("the guest CPU thread died while booting".into()));
            }
        };

        let (script, bad) = match std::env::var(SCRIPT_ENV) {
            Ok(text) if !SCRIPT_TAKEN.swap(true, Ordering::Relaxed) => Script::parse(&text),
            Ok(_) => {
                log::debug!(target: "core", "{SCRIPT_ENV}: the first boot's; this one has none");
                (Script::default(), Vec::new())
            }
            Err(_) => (Script::default(), Vec::new()),
        };
        for step in bad {
            log::warn!(target: "core", "{SCRIPT_ENV}: step '{step}' is not understood");
        }
        if !script.is_empty() {
            log::debug!(target: "core", "{SCRIPT_ENV}: a scripted session");
        }
        let now = Instant::now();
        let power = power::Power::default();
        power.set(settings.host_performance);
        let gpu = booted.shared.gpu().stats();
        let mut core = Self {
            power,
            flips_base: gpu.flips,
            booted_at: now,
            claim: Mutex::new(Some(claim)),
            shared: booted.shared,
            pads,
            title: booted.title,
            title_id: booted.title_id,
            cpu_backend: booted.cpu_backend,
            console_widescreen: settings.widescreen,
            guest: Mutex::new(Some(thread)),
            front: Mutex::new(Front {
                settings,
                paused: false,
                ended: None,
                first_step: None,
                script,
                pace: pacing::HoldPolicy::default(),
                pace_at: now,
                // The renderer counts for the process: from here, for this boot.
                pace_mark: (gpu.flips, gpu.vblanks),
                stats_at: now,
                stats: StatsMark::default(),
                pictures: 0,
                shown: false,
            }),
        };
        let mark = core.stats_mark(0);
        core.front.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner).stats = mark;
        Ok(core)
    }

    fn gpu(&self) -> &Gpu {
        self.shared.gpu()
    }

    /// Pauses the guest (the menu opened) or lets it go on.
    fn set_paused(&self, ui: &mut Front, paused: bool) {
        if ui.paused == paused {
            return;
        }
        ui.paused = paused;
        if paused {
            // The guest first: it may be waiting for the renderer, which
            // must keep working until the CPU has stopped.
            let stopped = {
                let mut run = lock(&self.shared.run);
                run.want_pause = true;
                self.shared.control.request_pause();
                let deadline = Instant::now() + PAUSE_WAIT;
                while run.phase == Phase::Running {
                    let left = deadline.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        break;
                    }
                    run = self
                        .shared
                        .run_cv
                        .wait_timeout(run, left)
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .0;
                }
                run.phase != Phase::Running
            };
            if !stopped {
                log::warn!(target: "core", "pause: the guest CPU did not stop within {PAUSE_WAIT:?}");
            }
            self.gpu().set_paused(true);
            if let Some(apu) = self.shared.apu()
                && !apu.pause()
            {
                log::warn!(target: "core", "pause: the APU's frame thread did not park");
            }
            log::debug!(target: "core", "paused (guest time {:.3} s)", self.shared.clock.now_ns() as f64 / 1e9);
        } else {
            let stood = self.shared.clock.now_ns();
            if let Some(apu) = self.shared.apu() {
                apu.resume();
            }
            self.gpu().set_paused(false);
            log::debug!(target: "core", "resume: guest time stood at {:.3} s", stood as f64 / 1e9);
            lock(&self.shared.run).want_pause = false;
            self.shared.run_cv.notify_all();
            log::debug!(target: "core", "resumed (guest time {:.3} s)", self.shared.clock.now_ns() as f64 / 1e9);
        }
    }

    /// Makes `new` the settings in effect: applied where they can be while
    /// the title runs.
    fn apply_settings(&self, ui: &mut Front, new: Settings) {
        let old = std::mem::replace(&mut ui.settings, new.clone());
        if old == new {
            return;
        }
        log::debug!(target: "core", "settings changed: {}", describe_change(&old, &new));
        // First: a restart reads them for the APU and the drives it makes.
        *lock(&self.shared.settings) = new.clone();
        self.gpu().apply_settings(&new);
        if old.render_scale != new.render_scale {
            // The renderer makes everything again from guest memory, which
            // the guest must not be writing meanwhile.
            let was_paused = ui.paused;
            self.set_paused(ui, true);
            let done = self.gpu().rescale();
            log::debug!(
                target: "core",
                "render scale {}x: {}",
                new.render_scale,
                if done { "applied" } else { "the renderer takes it when it next makes its device" }
            );
            self.set_paused(ui, was_paused);
        }
        if old.fast_disc != new.fast_disc {
            if guest::disc_speed_forced() {
                log::info!(target: "core", "disc speed: XBEMU_DISC_SPEED is set and stays");
            } else {
                self.shared.control.set_device_timing(guest::disc_speed(new.fast_disc));
            }
        }
        if old.host_performance != new.host_performance {
            self.power.set(new.host_performance);
        }
        if old.hrtf != new.hrtf
            && let Some(apu) = self.shared.apu()
        {
            apu.set_hrtf(new.hrtf);
        }
    }

    /// The counters the statistics line is the difference of. Write
    /// tracking's and the renderer's count for the process.
    fn stats_mark(&self, presents: u64) -> StatsMark {
        let c = &self.shared.counters;
        let tracker = self.shared.tracker.stats();
        let gpu = self.gpu().stats();
        StatsMark {
            traps: self.shared.cpu.traps.load(Ordering::Relaxed),
            exits: self.shared.cpu.exits.load(Ordering::Relaxed),
            mmio: c.mmio.load(Ordering::Relaxed),
            faults: c.faults.load(Ordering::Relaxed),
            raised: c.raised.load(Ordering::Relaxed),
            flips: gpu.flips,
            draws: gpu.draws,
            uneven: gpu.frame.uneven,
            presents,
            audio_frames: self.shared.apu().map_or(0, |a| a.frames_pushed()),
            first_writes: tracker.first_writes,
            stale: tracker.stale_accesses,
            apu_acks: c.apu_acks.load(Ordering::Relaxed),
            mailbox_waits: c.mailbox_waits.load(Ordering::Relaxed),
            usb: c.usb.load(Ordering::Relaxed),
            guest_cpu_ns: machine::guest_thread_cpu_ns(),
        }
    }

    /// The statistics line, every few seconds.
    fn log_stats(&self, ui: &mut Front, now: Instant) {
        let dt = now.duration_since(ui.stats_at);
        if dt < STATS_EVERY {
            return;
        }
        ui.stats_at = now;
        let gpu = self.gpu().stats();
        let mark = self.stats_mark(ui.pictures);
        let last = std::mem::replace(&mut ui.stats, mark);
        let s = dt.as_secs_f64();
        // (saturating: a savestate loaded since the last line puts the
        // title's own counts back)
        let per = |now: u64, then: u64| now.saturating_sub(then) as f64 / s;
        let holds = self.shared.clock.take_hold_stats();
        let draws = mark.draws.draws.saturating_sub(last.draws.draws);
        let of_draws =
            |now: u64, then: u64| now.saturating_sub(then) as f64 * 100.0 / draws.max(1) as f64;
        log::debug!(
            target: "core",
            "per s: {:.1} flips, {:.1} presents, {:.0} traps, {:.0} cpu exits, {:.0} mmio, {:.0} page faults ({:.0} first writes, {:.0} stale, {:.0} the title's), {:.0} audio frames, {:.0} APU interrupt acks, {:.0} mailbox waits, {:.0} USB register reads | holds {} (longest {:.1} ms, {:.1} ms left out) | guest CPU thread {:.0}% of a host core | {:.0} uneven frames, worst gap {:.0} ms | {:.0} draws ({:.0} a flip, {:.0}% sharing constants, {:.0}% joined into {:.0} batches) | irq pending {:04x}, guest time {:.1} s{}",
            per(mark.flips, last.flips),
            per(mark.presents, last.presents),
            per(mark.traps, last.traps),
            per(mark.exits, last.exits),
            per(mark.mmio, last.mmio),
            per(mark.faults, last.faults),
            per(mark.first_writes, last.first_writes),
            per(mark.stale, last.stale),
            per(mark.raised, last.raised),
            per(mark.audio_frames, last.audio_frames),
            per(mark.apu_acks, last.apu_acks),
            per(mark.mailbox_waits, last.mailbox_waits),
            per(mark.usb, last.usb),
            holds.holds,
            holds.longest_ns as f64 / 1e6,
            holds.left_out_ns as f64 / 1e6,
            mark.guest_cpu_ns.saturating_sub(last.guest_cpu_ns) as f64 / (s * 1e7),
            per(mark.uneven, last.uneven),
            gpu.frame.worst_frame_ms,
            draws as f64 / s,
            draws as f64 / mark.flips.saturating_sub(last.flips).max(1) as f64,
            of_draws(mark.draws.shared_constants, last.draws.shared_constants),
            of_draws(mark.draws.joined, last.draws.joined),
            per(mark.draws.batches, last.draws.batches),
            self.shared.hub.pending(),
            self.shared.clock.now_ns() as f64 / 1e9,
            if ui.paused { ", paused" } else { "" },
        );
    }

    /// The machine's state for the front end; a fatal condition is logged in
    /// full the first time it is seen.
    fn state(&self, ui: &mut Front) -> CoreState {
        if let Some(ended) = &ui.ended {
            return ended.clone();
        }
        let ended = match lock(&self.shared.run).phase.clone() {
            Phase::Fatal(why) => Some(CoreState::Fatal(why)),
            Phase::Exited => Some(CoreState::Exited),
            Phase::Relaunched(path) => Some(CoreState::Relaunched(path)),
            Phase::Running | Phase::Paused | Phase::Stopped => None,
        };
        let ended = ended.or_else(|| {
            let fatal = self.gpu().fatal()?;
            log::error!(target: "core", "the GPU cannot continue: {fatal}");
            Some(CoreState::Fatal(fatal.to_string()))
        });
        if let Some(state) = &ended {
            if let CoreState::Fatal(why) = state {
                log::error!(target: "core", "fatal: {why}");
            }
            ui.ended = ended.clone();
        }
        ended.unwrap_or(CoreState::Running)
    }

    /// **Hands the title what the four controller ports hold,** and says how
    /// the machine is. Call it as often as the controllers are read: at
    /// least once a frame of the title's video mode, and when the renderer
    /// woke the front end. It never waits.
    pub fn step(&self, pads: &[PadState; PORTS]) -> CoreState {
        let ui = &mut *lock(&self.front);
        let now = Instant::now();
        let first = *ui.first_step.get_or_insert(now);
        let mut pads = *pads;
        for (port, plugged) in ui.script.advance(now - first, &mut pads[0]) {
            log::debug!(target: "core", "controller port {}: {} (script)", port + 1,
                if plugged { "plugged in" } else { "unplugged" });
            self.pads.set_connected(port, plugged);
        }
        for (port, pad) in pads.iter().enumerate() {
            self.pads.set_pad(port, pad);
        }
        self.update_pacing(ui, now);
        self.log_stats(ui, now);
        self.state(ui)
    }

    /// **Stops the title, or lets it go on:** the guest CPU, the renderer and
    /// the sound stand still while it is stopped (a menu is open, a state is
    /// written). Guest time does not pass.
    pub fn set_running(&self, running: bool) {
        let ui = &mut *lock(&self.front);
        self.set_paused(ui, !running);
    }

    /// **What is called when the renderer has a new picture,** from its own
    /// threads, with no lock of the GPU held: a front end that waits for
    /// pictures wakes there. It must return at once.
    pub fn set_frame_waker(&self, wake: Arc<dyn Fn() + Send + Sync>) {
        self.gpu().set_frame_waker(Some(wake));
    }

    /// The device and driver UUIDs of the renderer's GPU, when it can share
    /// pictures (`VkPhysicalDeviceIDProperties`).
    #[must_use]
    pub fn gpu_uuids(&self) -> Option<([u8; 16], [u8; 16])> {
        self.gpu().uuids()
    }

    /// Turns sharing pictures with the front end's GPU on or off
    /// ([`Core::shared_picture`]). Off frees the buffers, which the front
    /// end must no longer use.
    ///
    /// # Errors
    /// On: the GPU cannot share, and why.
    #[cfg(unix)]
    pub fn share_pictures(&self, on: bool) -> Result<(), String> {
        self.gpu().share_pictures(on)
    }

    /// **The new picture, in a buffer that the front end shares,** never
    /// copied: or nothing for "the same as before". The protocol of the
    /// buffers is `xb_gpu::share`'s.
    ///
    /// # Errors
    /// The renderer could not make it.
    #[cfg(unix)]
    pub fn shared_picture(&self) -> Result<SharedPictures, String> {
        let shared = self.gpu().shared_picture()?;
        if shared.picture.is_some() {
            self.took_picture();
        }
        Ok(shared)
    }

    /// **The new picture in a linear RGBA8 DMA-BUF,** never copied through CPU memory, passed to
    /// `present` while its descriptor is held open. When `async_ring` is true, pipelines across
    /// a 3-slot ring and invokes `wait_slot(id)` before overwriting or resizing a slot. Returns
    /// `Ok(true)` if a new frame was shown.
    ///
    /// # Errors
    /// DMA-BUF export is unavailable or `present` returned an error.
    #[cfg(unix)]
    pub fn dmabuf_picture(
        &self,
        async_ring: bool,
        wait_slot: impl FnMut(u32),
        present: impl FnOnce(DmabufFrame) -> Result<(), String>,
    ) -> Result<bool, String> {
        let shown = self.gpu().dmabuf_picture(async_ring, wait_slot, present)?;
        if shown {
            self.took_picture();
        }
        Ok(shown)
    }

    /// **The new picture, which macOS shows from where it is,** or `None` when it is the same as
    /// before.
    ///
    /// # Errors
    /// The GPU shares no pictures, or failed.
    #[cfg(target_os = "macos")]
    pub fn picture(&self) -> Result<Option<GpuPicture>, String> {
        let picture = self.gpu().picture()?;
        if picture.is_some() {
            self.took_picture();
        }
        Ok(picture)
    }

    /// **The new picture in an Android `AHardwareBuffer`,** never copied through CPU memory, or
    /// `None` when unchanged.
    ///
    /// # Errors
    /// `AHardwareBuffer` export is unavailable or the GPU pass failed.
    #[cfg(target_os = "android")]
    pub fn ahb_picture(&self) -> Result<Option<AhbPicture>, String> {
        let pic = self.gpu().ahb_picture()?;
        if pic.is_some() {
            self.took_picture();
        }
        Ok(pic)
    }

    /// **The picture through memory:** RGBA rows from the top, without gaps,
    /// one call late (each call starts the next), or `None` when the call
    /// before started none.
    ///
    /// # Errors
    /// The renderer could not make it.
    pub fn read_picture(&self, into: &mut Vec<u8>) -> Result<Option<(u32, u32)>, String> {
        let size = self.gpu().read_picture(into)?;
        if size.is_some() {
            self.took_picture();
        }
        Ok(size)
    }

    /// The picture shown now, read at once: for a front end that looks now
    /// and then, such as the lab. `None` before the title showed one.
    ///
    /// # Errors
    /// The renderer could not make it.
    pub fn read_picture_now(&self, into: &mut Vec<u8>) -> Result<Option<(u32, u32)>, String> {
        self.gpu().read_picture_now(into)
    }

    /// Counts a picture the front end took, and logs the title's first.
    fn took_picture(&self) {
        let ui = &mut *lock(&self.front);
        ui.pictures += 1;
        if !ui.shown && self.gpu().stats().flips > self.flips_base {
            ui.shown = true;
            log::debug!(target: "core", "the title's first frame is shown ({:.1} s after the boot)",
                self.booted_at.elapsed().as_secs_f64());
        }
    }

    /// Whether the title draws 16:9, as its Direct3D presentation flags say;
    /// `None` before it says.
    #[must_use]
    pub fn title_wide(&self) -> Option<bool> {
        self.gpu().title_wide()
    }

    /// What a menu says of the running title: the CPU backend, and the shape
    /// that it draws.
    #[must_use]
    pub fn about(&self) -> String {
        let backend = match self.cpu_backend {
            "kvm" => "KVM",
            "x64" => "translator",
            other => other,
        };
        match picture_note(self.title_wide(), self.console_widescreen) {
            "" => backend.to_owned(),
            note => format!("{backend}, {note}"),
        }
    }

    /// Tells the core a host controller for `port` (0 to 3) came or went.
    ///
    /// The console's controllers are the core's own, not the host's: one
    /// is plugged into a port the first time a host controller is there for
    /// it (or a savestate says it was), and stays. A host controller that
    /// goes away leaves the port's input at rest; the title does not see a
    /// controller pulled, and a savestate does not depend on which pads the
    /// host has. [`Core::unplug_pad`] pulls one on purpose.
    pub fn set_pad_connected(&self, port: usize, connected: bool) {
        if connected {
            if self.pads.connected() >> port & 1 == 0 {
                log::debug!(target: "core", "controller port {}: plugged in", port + 1);
            }
            self.pads.set_connected(port, true);
        } else {
            log::debug!(target: "core", "controller port {}: the host's controller is gone; the port keeps its controller, at rest", port + 1);
        }
    }

    /// Pulls the controller out of `port` (0 to 3), as a player leaving
    /// would. The title sees it go.
    pub fn unplug_pad(&self, port: usize) {
        log::debug!(target: "core", "controller port {}: unplugged", port + 1);
        self.pads.set_connected(port, false);
    }

    /// The rumble motor speeds the title last set for `port`. Zero while the
    /// title is stopped.
    #[must_use]
    pub fn rumble(&self, port: usize) -> Rumble {
        if lock(&self.front).paused { Rumble::default() } else { self.pads.rumble(port) }
    }

    /// The settings in effect.
    #[must_use]
    pub fn settings(&self) -> Settings {
        lock(&self.front).settings.clone()
    }

    /// Replaces the settings, applied at once where they can be while the
    /// title runs. The CPU backend and the widescreen flag are taken at the
    /// next boot.
    pub fn set_settings(&self, settings: Settings) {
        let ui = &mut *lock(&self.front);
        self.apply_settings(ui, settings);
    }

    /// Facts about the session.
    #[must_use]
    pub fn info(&self) -> SessionInfo {
        SessionInfo {
            title: self.title.clone(),
            title_id: self.title_id,
            cpu_backend: self.cpu_backend.to_owned(),
        }
    }

    /// The whole machine as bytes: a savestate, which [`Core::load_state`]
    /// puts back while this title runs (in this session or a later one).
    /// The title is stopped for it and goes on afterwards. The shape a
    /// libretro core's `retro_serialize` needs. The bytes stand alone: they
    /// hold the files of the title's cache partitions too, which can be
    /// hundreds of megabytes (a slot keeps those beside it instead,
    /// [`Core::save_state_into`]).
    ///
    /// # Errors
    /// The title has ended, or part of the machine did not stop in time;
    /// nothing has changed then.
    pub fn save_state(&self) -> Result<Vec<u8>, String> {
        let (tx, rx) = std::sync::mpsc::channel();
        self.state_job(&mut lock(&self.front), state::StateJob::Save(None, tx), &rx)
            .map(|s| s.bytes)
    }

    /// A savestate whose hard disk files are kept in `files`, once each, by
    /// the names of their hashes: it gives the state, and the names of the
    /// files there that it needs. A front end keeps the files that any of
    /// its states needs.
    ///
    /// # Errors
    /// As [`Core::save_state`], or a file could not be kept.
    pub fn save_state_into(&self, files: &Path) -> Result<(Vec<u8>, Vec<String>), String> {
        let (tx, rx) = std::sync::mpsc::channel();
        let job = state::StateJob::Save(Some(files.to_owned()), tx);
        let saved = self.state_job(&mut lock(&self.front), job, &rx)?;
        let names = saved.disk.iter().map(xb_kernel::disk_hash_name).collect();
        Ok((saved.bytes, names))
    }

    /// Puts a state of this title back: [`Core::save_state`]'s bytes, or
    /// [`Core::save_state_into`]'s with the files it kept. The title's cache
    /// partitions become the state's; its saved games stay as they are, and
    /// the log says when they differ from the state's.
    ///
    /// # Errors
    /// The bytes are not a state of the running title on this RAM size, are
    /// cut short, of a newer build or from before states held the hard
    /// disk, or name hard disk files that are neither in them nor in
    /// `files`: nothing has changed. Or a section did not load, which leaves
    /// the machine unusable: the text says so, and [`Core::step`] reports the
    /// title as it then is.
    pub fn load_state(&self, bytes: &[u8], files: Option<&Path>) -> Result<(), String> {
        let (tx, rx) = std::sync::mpsc::channel();
        let job = state::StateJob::Load(bytes.to_vec(), files.map(Path::to_owned), tx);
        self.state_job(&mut lock(&self.front), job, &rx).map(|differ| {
            for line in differ {
                log::info!(target: "core", "state: the saved games differ: {line}");
            }
        })
    }

    /// Once a second: whether the title keeps its rate, and with that
    /// whether the frame-latency hold is taken (`pacing.rs`).
    fn update_pacing(&self, ui: &mut Front, now: Instant) {
        let dt = now.duration_since(ui.pace_at).as_secs_f64();
        if dt < 1.0 {
            return;
        }
        let stats = self.gpu().stats();
        let mark = (stats.flips, stats.vblanks);
        let last = std::mem::replace(&mut ui.pace_mark, mark);
        ui.pace_at = now;
        if ui.paused {
            return;
        }
        // (saturating: a savestate loaded puts the counts back)
        let per = |now: u64, then: u64| now.saturating_sub(then) as f64 / dt;
        let judged = ui.pace.second(per(mark.0, last.0), per(mark.1, last.1));
        // XBEMU_FRAME_HOLD=on|off (to compare): always, or never.
        let on = match std::env::var("XBEMU_FRAME_HOLD").as_deref() {
            Ok("on") => true,
            Ok("off") => false,
            _ => judged,
        };
        if on != self.shared.hold_wanted.swap(on, Ordering::Relaxed) {
            log::debug!(
                target: "core",
                "frame-latency hold {}: {:.0} frames a second at {:.0} refreshes",
                if on {
                    "on (the title keeps its rate)"
                } else {
                    "off (the title is not keeping its rate with it)"
                },
                per(mark.0, last.0),
                per(mark.1, last.1)
            );
        }
    }

    /// Hands the guest-CPU thread a savestate job at a pause and waits for
    /// its answer.
    fn state_job<T>(
        &self,
        ui: &mut Front,
        job: state::StateJob,
        answer: &std::sync::mpsc::Receiver<Result<T, String>>,
    ) -> Result<T, String> {
        let was_paused = ui.paused;
        self.set_paused(ui, true);
        let posted = {
            let mut run = lock(&self.shared.run);
            if run.phase == Phase::Paused {
                run.state_job = Some(job);
                self.shared.run_cv.notify_all();
                true
            } else {
                false
            }
        };
        let result = if posted {
            answer
                .recv_timeout(Duration::from_secs(20))
                .unwrap_or_else(|_| Err("the guest CPU thread did not answer".into()))
        } else {
            Err("the title is not running".into())
        };
        self.set_paused(ui, was_paused);
        result
    }

    /// The session's running totals.
    #[must_use]
    pub fn counters(&self) -> Counters {
        Counters {
            flips: self.gpu().stats().flips.saturating_sub(self.flips_base),
            guest_cpu_ns: machine::guest_thread_cpu_ns(),
            restarts: self.shared.restarts.load(Ordering::Relaxed),
        }
    }

    /// Counts of the title's draws since boot (all zero before the renderer
    /// runs): how many shared constants and were joined into batches.
    #[must_use]
    pub fn draw_stats(&self) -> DrawStats {
        self.gpu().stats().draws
    }

    /// Stops the guest and releases the devices, and the renderer's caches
    /// are saved. Another title can boot afterwards, or the same one again.
    pub fn shutdown(self) {
        self.stop();
    }

    /// The shutdown, in an order in which nothing waits on a part that is
    /// already gone: the guest CPU first (it may be waiting for the renderer
    /// or the APU), then the APU's frame thread, then the title in the
    /// renderer, which the process keeps for the next boot (`process`).
    fn stop(&self) {
        let Some(thread) = lock(&self.guest).take() else { return };
        log::debug!(target: "core", "shutting down");
        self.power.set(false);
        {
            let mut run = lock(&self.shared.run);
            run.quit = true;
            run.want_pause = false;
        }
        self.shared.control.request_stop();
        self.shared.run_cv.notify_all();
        if thread.join().is_err() {
            log::error!(target: "core", "the guest CPU thread panicked");
        }
        if let Some(apu) = lock(&self.shared.apu).take() {
            if !apu.stop() {
                log::warn!(target: "core", "the APU's frame thread did not park");
            }
            log::debug!(target: "core", "audio: {} frames went to the sink", apu.frames_pushed());
            // A process has one APU at a time: the next boot makes its own
            // once this one is gone. Other threads hold it only for a call.
            let deadline = Instant::now() + Duration::from_secs(2);
            while Arc::strong_count(&apu) > 1 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            if Arc::strong_count(&apu) > 1 {
                log::warn!(target: "core", "the APU is still in use: the next boot cannot make one");
            }
        }
        self.pads.stop_rumble();
        self.gpu().set_frame_waker(None);
        let gpu = self.gpu();
        let stats = gpu.stats();
        log::debug!(target: "core", "video: {} frames rendered, {} flipped, {} presents, {} vblanks (in this process)",
            stats.frames, stats.flips, stats.presents, stats.vblanks);
        let waits = self.shared.counters.frame_waits.load(Ordering::Relaxed);
        if waits != 0 {
            let held = self.shared.counters.frame_holds.load(Ordering::Relaxed);
            log::debug!(target: "core", "the renderer asked {waits} times for a frame-latency hold; {held} were taken");
        }
        // The title ends in the renderer, its caches are saved, and the
        // renderer, RAM and write tracking are as a new process has them.
        drop(lock(&self.claim).take());
        log::debug!(target: "core", "shut down");
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The fields that differ between two settings, for the log.
fn describe_change(old: &Settings, new: &Settings) -> String {
    let mut parts = Vec::new();
    let mut note = |name: &str, a: String, b: String| {
        if a != b {
            parts.push(format!("{name} {a} -> {b}"));
        }
    };
    note("render scale", old.render_scale.to_string(), new.render_scale.to_string());
    note("aspect", format!("{:?}", old.aspect), format!("{:?}", new.aspect));
    note("widescreen", old.widescreen.to_string(), new.widescreen.to_string());
    note("FXAA", old.fxaa.to_string(), new.fxaa.to_string());
    note("anisotropy", old.anisotropy.to_string(), new.anisotropy.to_string());
    note("vsync", old.vsync.to_string(), new.vsync.to_string());
    note("show FPS", old.show_fps.to_string(), new.show_fps.to_string());
    note("fullscreen", old.fullscreen.to_string(), new.fullscreen.to_string());
    note("fast disc", old.fast_disc.to_string(), new.fast_disc.to_string());
    note("host performance", old.host_performance.to_string(), new.host_performance.to_string());
    note("volume", old.volume.to_string(), new.volume.to_string());
    note("hrtf", old.hrtf.to_string(), new.hrtf.to_string());
    note("full DSP", old.full_dsp.to_string(), new.full_dsp.to_string());
    note("AV pack", format!("{:?}", old.av_pack), format!("{:?}", new.av_pack));
    note("region", format!("{:?}", old.region), format!("{:?}", new.region));
    note("PAL-60", old.pal60.to_string(), new.pal60.to_string());
    note("prebuild shaders", old.prebuild_shaders.to_string(), new.prebuild_shaders.to_string());
    note("cpu", format!("{:?}", old.cpu), format!("{:?}", new.cpu));
    note("menu combo", format!("{:04x}", old.menu_combo), format!("{:04x}", new.menu_combo));
    parts.join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_menu_says_which_shape_the_title_draws_and_when_it_ignores_widescreen() {
        assert_eq!(picture_note(None, true), "");
        assert_eq!(picture_note(Some(true), true), "draws 16:9");
        assert_eq!(picture_note(Some(true), false), "draws 16:9");
        assert_eq!(picture_note(Some(false), false), "draws 4:3");
        assert_eq!(picture_note(Some(false), true), "draws 4:3, ignores widescreen");
    }

    #[test]
    fn a_change_is_described_by_the_fields_that_differ() {
        let old = Settings::default();
        let new = Settings { show_fps: true, volume: 50, ..Settings::default() };
        assert_eq!(describe_change(&old, &new), "show FPS false -> true, volume 100 -> 50");
    }
}

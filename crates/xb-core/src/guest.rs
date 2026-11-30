//! The guest-CPU thread: builds the machine, boots the title and runs it.
//!
//! The CPU backend, the kernel and the register-level devices live on this
//! thread and nowhere else. The front end's thread gets an `Arc<Shared>`
//! back and talks to this one through it (pause, stop) and through the
//! handles the kernel gives out.

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::Sender;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use xb_apu::{Apu, ApuOptions, AudioSink, GuestRam};
use xb_cpu::Cpu;
use xb_devices::{Aci, Nic, Ohci, PadPorts, Ports};
use xb_formats::block::BlockSource;
use xb_gpu::{Gpu, GpuConfig, MemEvents, SurfaceProvider};
use xb_kernel::{
    BootInfo, BootOptions, ConsoleConfig, Handles, Kernel, KernelConfig, Persisted, RunOutcome,
    TitleExit,
};
use xb_mem::{Ram, WriteTracker};
use xb_types::irq::IrqHub;
use xb_types::mem::PhysMem;
use xb_types::settings::{CpuBackend, Settings};

use crate::bus::{Devices, MISC_BASE, MachineBus, MachinePlatform};
use crate::machine::{
    CpuShared, MachineCpu, Phase, Relocate, Shared, ToRenderer, lock, mark_guest_thread,
    unmark_guest_thread,
};

/// The end of the device windows the machine maps: the KVM backend keeps the
/// three pages from here (`xb_cpu_kvm::SYSTEM_VA`).
const DEVICE_END: u32 = 0xFFFE_0000;

/// What the guest-CPU thread needs to build the machine.
pub(crate) struct Build {
    pub(crate) disc: Arc<dyn BlockSource>,
    pub(crate) ram: Ram,
    pub(crate) settings: Settings,
    pub(crate) hdd_root: PathBuf,
    pub(crate) cache_dir: PathBuf,
    pub(crate) surface: Arc<dyn SurfaceProvider>,
    pub(crate) audio: Arc<dyn AudioSink>,
    pub(crate) pads: PadPorts,
}

/// What the front end's thread gets back from a successful boot.
pub(crate) struct Booted {
    pub(crate) shared: Arc<Shared>,
    pub(crate) title: String,
    pub(crate) title_id: u32,
    pub(crate) cpu_backend: &'static str,
}

/// Creates the CPU backend the settings ask for.
fn make_cpu(choice: CpuBackend, ram: &Ram) -> Result<Box<dyn Cpu>, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use xb_cpu_kvm::KvmCpu;
        use xb_cpu_x64::X64Cpu;
        let kvm = || KvmCpu::new(ram.fd(), ram.size()).map(|c| Box::new(c) as Box<dyn Cpu>);
        let x64 = || X64Cpu::new(ram.fd(), ram.size()).map(|c| Box::new(c) as Box<dyn Cpu>);
        match choice {
            CpuBackend::Kvm => {
                log::debug!(target: "core", "cpu: KVM (chosen in the settings)");
                kvm().map_err(|e| format!("KVM was asked for but cannot be used: {e}"))
            }
            CpuBackend::Translator => {
                log::debug!(target: "core", "cpu: the x86-64 translator (chosen in the settings)");
                x64().map_err(|e| format!("the translator cannot start: {e}"))
            }
            CpuBackend::Auto => match KvmCpu::probe().and_then(|()| kvm()) {
                Ok(cpu) => {
                    log::debug!(target: "core", "cpu: KVM (/dev/kvm is usable)");
                    Ok(cpu)
                }
                Err(why) => {
                    log::info!(target: "core", "cpu: the x86-64 translator (KVM is not usable: {why})");
                    x64().map_err(|e| format!("no CPU backend: KVM: {why}; translator: {e}"))
                }
            },
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        // The interpreter is the one backend on this host: it stands in for
        // the translator.
        use xb_cpu_interp::InterpCpu;
        match choice {
            CpuBackend::Kvm => Err("KVM was asked for but exists on Linux x86-64 only".into()),
            CpuBackend::Auto | CpuBackend::Translator => {
                log::debug!(target: "core", "cpu: the interpreter (the only backend on this host)");
                Ok(Box::new(InterpCpu::new(ram.clone())))
            }
        }
    }
}

/// What stays when the console restarts into another XBE: the CPU backend,
/// the renderer (a process can create it once) and what `Shared` holds, with
/// what is needed to boot again.
pub(crate) struct Hardware {
    pub(crate) shared: Arc<Shared>,
    pub(crate) cpu: MachineCpu,
    handles: Handles,
    /// The renderer's callbacks, for the kernel's page moves.
    renderer_events: Arc<OnceLock<MemEvents>>,
    console: ConsoleConfig,
    disc: Arc<dyn BlockSource>,
    hdd_root: PathBuf,
    audio: Arc<dyn AudioSink>,
    pads: PadPorts,
    /// The title the disc boots into, whatever XBE of it runs later: its
    /// savestates are kept under this one.
    pub(crate) title_id: u32,
    pub(crate) title: String,
    /// The XBE the disc boots into, as the kernel named it.
    pub(crate) first_xbe: String,
}

/// The machine as the guest-CPU thread holds it: the hardware, and what is
/// made anew for each XBE.
pub(crate) struct Machine {
    pub(crate) hw: Hardware,
    pub(crate) kernel: Kernel,
    pub(crate) bus: MachineBus,
    platform: MachinePlatform,
    /// The XBE that runs, as the kernel named it.
    pub(crate) xbe: String,
    started: Instant,
    /// The pictures shown before this XBE.
    flips: u64,
    restarts: Restarts,
}

/// What a restart boots.
pub(crate) enum Next {
    /// The XBE a title's launch data page names, with the page and what the
    /// title left in memory.
    Launch(Vec<u8>),
    /// This XBE, for a savestate of it to be loaded over.
    State(String),
}

/// A title that restarts within this, without a picture, does so at once.
const AT_ONCE: Duration = Duration::from_secs(3);

/// The restarts at once, one after the other, that are still taken. Titles
/// chain a launcher or two; one that goes on like this does not get anywhere.
const MAX_AT_ONCE: u32 = 8;

/// Counts a title's restarts at once, to end one that does nothing else.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Restarts {
    at_once: u32,
}

impl Restarts {
    /// The XBE restarts after it ran for `ran`. False if it is to end. One
    /// that showed a picture is getting somewhere, however soon it
    /// restarts: a player who presses a button at once in each menu of Halo
    /// 2's map pack goes back and forth between two executables.
    fn allow(&mut self, ran: Duration, showed: bool) -> bool {
        self.at_once = if ran < AT_ONCE && !showed { self.at_once + 1 } else { 0 };
        self.at_once <= MAX_AT_ONCE
    }
}

/// Overrides `Settings::fast_disc` for this run: `console` (reads take the
/// console drives' time, which a few titles need and which makes a level's
/// first load as long as the console's), `quarter` or `fast`. The reference's
/// `devtime=` option; a title that needs the drives' own time keeps it.
const DISC_SPEED_ENV: &str = "XBEMU_DISC_SPEED";

fn disc_speed_from_env() -> Option<xb_fs::TimingMode> {
    let text = std::env::var(DISC_SPEED_ENV).ok()?;
    let mode = xb_fs::TimingMode::from_name(&text);
    match mode {
        Some(mode) => log::info!(target: "core", "{DISC_SPEED_ENV}: disc speed {mode:?}"),
        None => {
            log::warn!(target: "core", "{DISC_SPEED_ENV}: '{text}' is not console, quarter or fast; the console's speed is kept");
        }
    }
    mode
}

/// The drives' timing for the "Disc speed" setting.
pub(crate) const fn disc_speed(fast: bool) -> xb_fs::TimingMode {
    if fast { xb_fs::TimingMode::Off } else { xb_fs::TimingMode::Console }
}

/// Whether the environment chose the disc speed for this run, over the
/// setting.
pub(crate) fn disc_speed_forced() -> bool {
    std::env::var(DISC_SPEED_ENV).is_ok_and(|text| xb_fs::TimingMode::from_name(&text).is_some())
}

/// Makes the hardware. Nothing is booted yet.
fn hardware(b: Build) -> Result<Hardware, String> {
    let ram = b.ram;
    let cpu_shared = Arc::new(CpuShared::new());
    let mut cpu = MachineCpu::new(make_cpu(b.settings.cpu, &ram)?, cpu_shared.clone());
    let tracker = Arc::new(WriteTracker::new(ram.size(), cpu.protector()));
    let hub = Arc::new(IrqHub::new());
    let handles = Handles::default();
    hub.set_kick(Box::new({
        let wake = handles.wake.clone();
        move || wake.wake()
    }));
    let shared = Arc::new(Shared::new(
        ram.clone(),
        tracker.clone(),
        cpu_shared,
        hub.clone(),
        handles.clone(),
        b.settings.clone(),
    ));

    // The renderer keeps the RAM mapping for the rest of the process; this
    // handle is never dropped so the mapping never goes.
    let forever: &'static Ram = Box::leak(Box::new(ram));
    let mut gpu_cfg = GpuConfig::from_settings(&b.settings, &b.cache_dir);
    // The frame rate is drawn by the core's own overlay (`xb-menu`).
    gpu_cfg.show_fps = false;
    // SAFETY: `forever` is a leaked handle of the shared RAM mapping, so the
    // pointer stays valid for reads and writes of `size` bytes from any
    // thread until the process ends; the mapping is shared memory, which
    // tolerates the renderer's accesses racing with the guest's.
    let gpu = unsafe {
        Gpu::new(shared.clone(), forever.as_ptr(), forever.size(), hub, gpu_cfg, Some(b.surface))
    }
    .map_err(|e| format!("the GPU: {e}"))?;
    let events = gpu.mem_events();
    let renderer_events = Arc::new(OnceLock::new());
    let _ = renderer_events.set(events);
    tracker.set_events(Some(Arc::new(ToRenderer(events))));
    if shared.gpu.set(gpu).is_err() {
        return Err("the GPU exists twice".into());
    }
    let gpu = shared.gpu.get().ok_or("the GPU is gone")?;

    // Registers whose reads are plain memory are read by the guest without
    // leaving it, where the backend can do that.
    if std::env::var_os("XBEMU_NO_READ_THROUGH").is_none() {
        let mut n = 0;
        let mut bytes = 0u32;
        for (off, len, host) in gpu.read_through() {
            if cpu.read_through(xb_gpu::NV2A_MMIO_BASE + off, len, host) {
                n += 1;
                bytes += len;
            }
        }
        log::debug!(target: "core", "register reads without an exit: {n} NV2A ranges, {} KiB", bytes >> 10);
    }

    Ok(Hardware {
        shared,
        cpu,
        handles,
        renderer_events,
        console: ConsoleConfig::from_settings(&b.settings),
        disc: b.disc,
        hdd_root: b.hdd_root,
        audio: b.audio,
        pads: b.pads,
        title_id: 0,
        title: String::new(),
        first_xbe: String::new(),
    })
}

impl Hardware {
    /// Boots an XBE on the hardware, which holds nothing of another: the
    /// kernel, the APU and the register-level devices are new. `xbe` and the
    /// rest are [`BootOptions`]'.
    fn start(
        mut self,
        xbe: Option<String>,
        launch_page: Option<Vec<u8>>,
        persisted: Option<Persisted>,
        restarts: Restarts,
    ) -> Result<(Machine, BootInfo), String> {
        let shared = self.shared.clone();
        let (ram, hub) = (shared.ram.clone(), shared.hub.clone());
        let gpu = shared.gpu.get().ok_or("the GPU is gone")?;

        let mut cfg = KernelConfig::new(ram.clone(), hub.clone());
        // XBEMU_WAIT_LOOPS=off (to compare): the title's wait loops run as guest code.
        cfg.wait_loops = std::env::var("XBEMU_WAIT_LOOPS").as_deref() != Ok("off");
        cfg.tracker = Some(shared.tracker.clone());
        cfg.relocate_hooks = Box::new(Relocate {
            tracker: shared.tracker.clone(),
            events: self.renderer_events.clone(),
        });
        cfg.console = self.console.clone();
        let fast_disc = lock(&shared.settings).fast_disc;
        cfg.console.device_timing = disc_speed_from_env().or(Some(disc_speed(fast_disc)));
        cfg.handles = self.handles.clone();
        let mut kernel = Kernel::new(cfg, &mut self.cpu).map_err(|e| format!("the kernel: {e}"))?;

        // The device windows, identity mapped: the NV2A, and above it one run
        // for the APU, AC'97, USB and NIC with the catch-all register file
        // between them, as the reference registers them.
        for (base, len) in
            [(xb_gpu::NV2A_MMIO_BASE, xb_gpu::NV2A_MMIO_SIZE), (MISC_BASE, DEVICE_END - MISC_BASE)]
        {
            if !kernel.map_device(base, base, len) {
                return Err(format!("the device window at {base:08x} cannot be mapped"));
            }
        }

        let info = kernel
            .boot(
                &mut self.cpu,
                BootOptions {
                    disc: Some(self.disc.clone()),
                    hdd_root: self.hdd_root.clone(),
                    xbe_path: xbe,
                    launch_page,
                    persisted,
                },
            )
            .map_err(|e| e.0)?;
        if !info.unimplemented.is_empty() {
            log::debug!(target: "core", "the title imports {} kernel functions that are not implemented: {}",
                info.unimplemented.len(), info.unimplemented.join(", "));
        }
        // The renderer reads the XBE's headers through the page table.
        kernel.sync_cpu(&mut self.cpu);
        gpu.title_start().map_err(|e| format!("the renderer: {e}"))?;

        let (bus, platform) = self.devices()?;
        log::debug!(
            target: "core",
            "booted '{}' ({:08x}) from {}: entry {:08x}, {} MiB of RAM, {} CPU",
            info.title_name, info.title_id, info.xbe_path, info.entry, ram.size() >> 20,
            self.cpu.name()
        );
        let xbe = info.xbe_path.clone();
        let (started, flips) = (Instant::now(), self.flips());
        Ok((Machine { hw: self, kernel, bus, platform, xbe, started, flips, restarts }, info))
    }

    /// The pictures shown so far, by every XBE.
    fn flips(&self) -> u64 {
        self.shared.gpu.get().map_or(0, |g| g.stats().flips)
    }

    /// The APU and the register-level devices, as at power-on.
    fn devices(&self) -> Result<(MachineBus, MachinePlatform), String> {
        let shared = &self.shared;
        let (ram, hub) = (&shared.ram, &shared.hub);
        let options = ApuOptions { volume: shared.volume(), ..ApuOptions::default() };
        // SAFETY: the pointer is the RAM mapping's, valid for `size` bytes and
        // page aligned; `shared` holds a `Ram` handle for as long as the APU
        // (which `Core::shutdown` drops before it lets go of `shared`, and
        // `drop_devices` before another is made) exists.
        let guest_ram = unsafe { GuestRam::new(ram.as_ptr(), ram.size()) };
        let apu = Arc::new(
            Apu::new(guest_ram, hub.clone(), shared.clone(), self.audio.clone(), &options)
                .map_err(|e| format!("the APU: {e}"))?,
        );
        *lock(&shared.apu) = Some(apu.clone());
        // The volume changed since it was read.
        apu.set_volume(shared.volume());
        // At a pause (a savestate of another XBE) it stays held until the
        // front end's thread resumes it.
        if lock(&shared.run).phase == Phase::Paused && !apu.pause() {
            log::warn!(target: "core", "restart: the APU's frame thread did not park");
        }
        apu.start();

        let mem: Arc<dyn PhysMem> = Arc::new(ram.clone());
        let clock = {
            let clock = self.handles.clock.clone();
            Arc::new(move || clock.now_ns())
        };
        let dev = Rc::new(RefCell::new(Devices::new(
            Ohci::new(mem.clone(), hub.clone(), clock.clone(), self.pads.clone()),
            Aci::new(mem, hub.clone()),
            Nic::new(hub.clone()),
            Ports::new(clock, shared.clone()),
        )));
        let bus = MachineBus::new(shared.clone(), apu.clone(), dev.clone());
        Ok((bus, MachinePlatform::new(shared.clone(), apu, dev)))
    }

    /// Ends the APU and the register-level devices. A process has one APU,
    /// so this waits for the front end's thread to be done with it.
    fn drop_devices(&self, bus: MachineBus, platform: MachinePlatform) -> Result<(), String> {
        drop((bus, platform));
        let Some(apu) = lock(&self.shared.apu).take() else { return Ok(()) };
        // Nobody else can take it from here on.
        let deadline = Instant::now() + Duration::from_secs(2);
        while Arc::strong_count(&apu) > 1 {
            if Instant::now() >= deadline {
                return Err("the APU is still in use".into());
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        drop(apu);
        self.pads.stop_rumble();
        Ok(())
    }
}

impl Machine {
    /// The console restarts and boots `next`. The machine is gone if that
    /// fails, and the text says why. Outside [`Kernel::run`] only.
    ///
    /// As on the console RAM is kept, so the GPU's images go back to it
    /// first. The order matters: nothing of the old title may write to RAM
    /// once it is cleared for the next.
    pub(crate) fn restart(self, next: Next) -> Result<Self, String> {
        let t0 = Instant::now();
        let Self { mut hw, kernel, bus, platform, restarts, .. } = self;
        let shared = hw.shared.clone();
        let gpu = shared.gpu.get().ok_or("the GPU is gone")?;
        hw.drop_devices(bus, platform)?;
        let (xbe, page, persisted) = match next {
            Next::Launch(page) => {
                if !gpu.write_back() {
                    log::warn!(target: "core", "restart: the GPU's images did not come back; memory is kept as it stands");
                }
                (None, Some(page), Some(kernel.persisted()))
            }
            Next::State(xbe) => (Some(xbe), None, None),
        };
        // The drives finish what they hold, so the saved games are whole
        // before the next title opens them.
        kernel.retire(&mut hw.cpu);
        if !gpu.title_stop() {
            return Err("the renderer did not stop for the restart".into());
        }
        shared.hub.lower_all();
        // The renderer lets go of the pages before they are open again.
        let size = shared.ram.size();
        shared.tracker.set_dirty(0, size);
        shared.tracker.reset();
        shared.ram.fill(0, 0, size as usize);
        hw.cpu.invalidate_code(0, size);

        let (machine, info) = hw.start(xbe, page, persisted, restarts)?;
        shared.restarts.fetch_add(1, Ordering::Relaxed);
        log::debug!(target: "core", "restarted into {} in {:.0} ms", info.xbe_path,
            t0.elapsed().as_secs_f64() * 1e3);
        Ok(machine)
    }
}

fn build(b: Build) -> Result<(Machine, Booted), String> {
    let hw = hardware(b)?;
    let (mut machine, info) = hw.start(None, None, None, Restarts::default())?;
    machine.hw.title_id = info.title_id;
    machine.hw.title.clone_from(&info.title_name);
    machine.hw.first_xbe.clone_from(&machine.xbe);
    let booted = Booted {
        shared: machine.hw.shared.clone(),
        title: info.title_name,
        title_id: info.title_id,
        cpu_backend: machine.hw.cpu.name(),
    };
    Ok((machine, booted))
}

/// The run loop: guest code until the front end stops it or the title ends
/// without another to boot. `None` if a restart failed.
fn run(mut m: Machine) -> Option<Machine> {
    let shared = m.hw.shared.clone();
    let failed = |why: String| {
        log::error!(target: "core", "{why}");
        lock(&shared.run).phase = Phase::Fatal(why);
        shared.run_cv.notify_all();
    };
    // RDTSC counts guest time from the first instruction on, whichever
    // backend runs it (KVM's guest reads the processor's own counter).
    m.hw.cpu.set_tsc(shared.tsc());
    loop {
        let outcome = m.kernel.run(&mut m.hw.cpu, &mut m.bus, &mut m.platform);
        let mut run = lock(&shared.run);
        match outcome {
            RunOutcome::Paused => {
                run.phase = Phase::Paused;
                shared.run_cv.notify_all();
                while run.want_pause && !run.quit {
                    if let Some(job) = run.state_job.take() {
                        // A savestate, taken or put back while everything
                        // stands still.
                        drop(run);
                        m = match m.state_job(job) {
                            Ok(m) => m,
                            Err(why) => {
                                failed(why);
                                return None;
                            }
                        };
                        run = lock(&shared.run);
                        continue;
                    }
                    run =
                        shared.run_cv.wait(run).unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                if run.quit {
                    run.phase = Phase::Stopped;
                    break;
                }
                run.phase = Phase::Running;
                shared.run_cv.notify_all();
                // Guest time stood still for the pause, or a state moved
                // it: the processor's own counter follows.
                m.hw.cpu.set_tsc(shared.tsc());
            }
            RunOutcome::Stopped => {
                if run.quit {
                    run.phase = Phase::Stopped;
                    break;
                }
            }
            RunOutcome::Exit(TitleExit::Relaunch { xbe_path, launch_page }) => {
                let showed = m.hw.flips() != m.flips;
                if !m.restarts.allow(m.started.elapsed(), showed) {
                    log::error!(target: "core", "the title restarts again and again without a picture (now into {xbe_path})");
                    run.phase = Phase::Relaunched(xbe_path);
                    break;
                }
                // The phase stays `Running`: a pause asked for meanwhile is
                // the next kernel's to take.
                drop(run);
                log::info!(target: "core", "the title restarts into {xbe_path}");
                m = match m.restart(Next::Launch(launch_page)) {
                    Ok(m) => m,
                    Err(why) => {
                        failed(format!("the title restarted into {xbe_path}, which failed: {why}"));
                        return None;
                    }
                };
                m.hw.cpu.set_tsc(shared.tsc());
            }
            RunOutcome::Exit(exit) => {
                run.phase = match exit {
                    TitleExit::Relaunch { xbe_path, .. } => Phase::Relaunched(xbe_path),
                    TitleExit::Firmware { routine, launch_path, dashboard_missing } => {
                        log::info!(target: "core", "the title returned to the firmware (routine {routine}, launch path '{launch_path}'{})",
                            if dashboard_missing { ", for a dashboard that is not installed" } else { "" });
                        Phase::Exited
                    }
                    TitleExit::Shutdown => {
                        log::info!(target: "core", "the title shut the console down");
                        Phase::Exited
                    }
                };
                break;
            }
            RunOutcome::Fatal(report) => {
                // The kernel has logged the whole report.
                run.phase = Phase::Fatal(format!("{} ({})", report.reason, report.registers));
                break;
            }
        }
    }
    shared.run_cv.notify_all();
    Some(m)
}

/// The guest-CPU thread's body. Sends the boot's result once, then runs the
/// title until asked to stop.
pub(crate) fn thread_main(build_with: Build, booted: &Sender<Result<Booted, String>>) {
    mark_guest_thread();
    let machine = match build(build_with) {
        Ok((machine, info)) => {
            if booted.send(Ok(info)).is_err() {
                return;
            }
            machine
        }
        Err(why) => {
            let _ = booted.send(Err(why));
            return;
        }
    };
    let machine = run(machine);
    unmark_guest_thread();
    let calls = machine.as_ref().map_or(0, |m| m.kernel.call_count());
    log::debug!(target: "core", "the guest CPU stopped after {calls} kernel calls");
    if machine.as_ref().is_some_and(|m| m.kernel.tables_edited()) {
        log::debug!(target: "core", "the title changed the processor's own tables");
    }
    // The bus and the platform (the register-level devices and this
    // thread's reference to the APU), the kernel and the CPU end here.
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_title_that_only_restarts_is_ended_and_one_that_runs_is_not() {
        let mut r = Restarts::default();
        assert!((0..MAX_AT_ONCE).all(|_| r.allow(Duration::from_millis(40), false)));
        assert!(!r.allow(Duration::from_millis(40), false));

        // A launcher before each game of a collection, all day long.
        let mut r = Restarts::default();
        for _ in 0..10 * MAX_AT_ONCE {
            assert!(r.allow(Duration::from_millis(40), false));
            assert!(r.allow(AT_ONCE, false));
        }

        // Somebody who is quick in menus.
        let mut r = Restarts::default();
        assert!((0..10 * MAX_AT_ONCE).all(|_| r.allow(Duration::from_secs(1), true)));
    }
}

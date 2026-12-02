//! What a process keeps from one boot to the next.
//!
//! The renderer keeps its state in C globals and is made once in a process
//! (`xb-gpu`'s "One `Gpu` per process"); it keeps the guest RAM, the
//! interrupt hub and the `GpuHost` it was made with. So the first boot makes
//! them and leaves them here, and every later boot takes them:
//!
//! - the [`Gpu`] and the guest RAM, of the first boot's size;
//! - the interrupt hub the GPU drives; its kick wakes the machine of the
//!   moment through [`Link`];
//! - write tracking and the shared copy of the guest's page table, which the
//!   renderer reads on its hot paths, and [`Link`], the `GpuHost` that
//!   reaches the rest of the machine of the moment;
//! - forwarders for the CPU backend's page protection and the front end's
//!   window, both of which a boot brings anew.
//!
//! Everything else is made again for each boot: the CPU backend (a KVM VM or
//! a translator), the kernel and its handles, the APU, the devices and
//! `Shared`. A boot claims the process ([`claim`]), so one title runs at a
//! time; the claim's end ([`Claim`]'s drop, after the guest CPU and the APU
//! have stopped) ends the title in the renderer, saves its caches and puts
//! the kept parts back as a new process has them. [`before_exit`] stops the
//! renderer for good.

use std::ffi::CStr;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use xb_gpu::{Gpu, GpuConfig, SurfaceProvider, VkInstance, VkSurfaceKHR};
use xb_mem::{Ram, WriteTracker};
use xb_types::irq::IrqHub;
use xb_types::mem::{Access, PageProtector};
use xb_types::settings::Settings;

use crate::machine::{CpuShared, Link, ToRenderer};

/// The process's parts that outlive a boot.
pub(crate) struct Process {
    pub(crate) gpu: Gpu,
    /// The mapping the renderer was given. Never dropped: the renderer's
    /// threads use it until the process ends.
    pub(crate) ram: Ram,
    pub(crate) hub: Arc<IrqHub>,
    pub(crate) tracker: Arc<WriteTracker>,
    pub(crate) cpu: Arc<CpuShared>,
    pub(crate) link: Arc<Link>,
    protector: Arc<ProtectorSlot>,
    surface: Arc<SurfaceSlot>,
}

/// The process-wide slot.
struct Slot {
    process: Option<&'static Process>,
    /// A boot holds the process ([`Claim`]).
    claimed: bool,
    /// Why no title can boot in this process any more.
    spent: Option<String>,
}

static SLOT: Mutex<Slot> = Mutex::new(Slot { process: None, claimed: false, spent: None });

fn slot() -> std::sync::MutexGuard<'static, Slot> {
    SLOT.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The right to boot a title: one at a time in a process. Its drop ends the
/// title in the renderer ([`Process::release`]); the guest CPU and the APU
/// must have stopped by then.
pub(crate) struct Claim(());

impl Drop for Claim {
    fn drop(&mut self) {
        let mut slot = slot();
        if let Some(process) = slot.process
            && let Err(why) = process.release()
        {
            log::error!(target: "core", "{why}: no other title can boot in this process");
            slot.spent = Some(why);
        }
        slot.claimed = false;
    }
}

/// Claims the process for a boot whose title needs `ram_size` bytes of RAM,
/// and gives the RAM it is to run in: the process's own, or a new mapping
/// for the first boot.
///
/// # Errors
/// A title runs already, the renderer cannot take another (it stopped or
/// lost its device), the RAM cannot be made, or the title needs another
/// amount of RAM than the renderer was made for (a debug kit's 128 MiB
/// after a retail title's 64, or the other way round). The renderer takes
/// the size once, so such a title needs a new process.
pub(crate) fn claim(ram_size: u32) -> Result<(Claim, Ram), String> {
    let mut slot = slot();
    if slot.claimed {
        return Err("a title is already running in this process".into());
    }
    if let Some(why) = &slot.spent {
        return Err(format!("{why}: a new process is needed"));
    }
    let ram = match slot.process {
        None => Ram::new(ram_size).map_err(|e| format!("cannot create guest RAM: {e}"))?,
        Some(p) => {
            if let Some(fatal) = p.gpu.fatal() {
                return Err(format!(
                    "the renderer stopped earlier in this process ({fatal}): a new process is needed"
                ));
            }
            if p.ram.size() != ram_size {
                return Err(format!(
                    "the title needs {} MiB of RAM and this process's renderer was made for {} MiB: a new process is needed",
                    ram_size >> 20,
                    p.ram.size() >> 20
                ));
            }
            p.ram.clone()
        }
    };
    slot.claimed = true;
    Ok((Claim(()), ram))
}

/// The process's parts for a boot, on the guest-CPU thread: made with `ram`
/// the first time, and made ready for another title after that. `ram` is
/// what [`claim`] gave.
pub(crate) fn for_boot(
    ram: &Ram,
    settings: &Settings,
    cache_dir: &Path,
    surface: Arc<dyn SurfaceProvider>,
) -> Result<&'static Process, String> {
    let mut slot = slot();
    if let Some(process) = slot.process {
        process.prepare(settings, surface)?;
        return Ok(process);
    }
    let process = Process::new(ram, settings, cache_dir, surface)?;
    let process: &'static Process = Box::leak(Box::new(process));
    slot.process = Some(process);
    Ok(process)
}

/// Stops the renderer before the process exits: its timers and presenting,
/// and its shader caches are saved again. Call after the last
/// [`crate::Core`] has shut down and before the window it presented to
/// goes. No title can boot in the process afterwards. Does nothing while a
/// title runs, or when no title was booted.
pub fn before_exit() {
    let mut slot = slot();
    if slot.claimed {
        log::warn!(target: "core", "a title still runs: the renderer is left as it is");
        return;
    }
    if let Some(process) = slot.process {
        process.gpu.shutdown();
        slot.spent = Some("the renderer was stopped for the process's exit".into());
    }
}

impl Process {
    /// The first boot's: the renderer and what it keeps.
    fn new(
        ram: &Ram,
        settings: &Settings,
        cache_dir: &Path,
        surface: Arc<dyn SurfaceProvider>,
    ) -> Result<Self, String> {
        let protector = Arc::new(ProtectorSlot::default());
        let tracker = Arc::new(WriteTracker::new(ram.size(), protector.clone()));
        let cpu = Arc::new(CpuShared::new());
        let link = Arc::new(Link::new(ram.clone(), tracker.clone(), cpu.clone()));
        let hub = Arc::new(IrqHub::new());
        hub.set_kick(Box::new({
            let link = link.clone();
            move || xb_gpu::GpuHost::kick(&*link)
        }));
        let surface = Arc::new(SurfaceSlot(RwLock::new(surface)));
        let mut gpu_cfg = GpuConfig::from_settings(settings, cache_dir);
        // The frame rate is drawn by the core's own overlay (`xb-menu`).
        gpu_cfg.show_fps = false;
        // SAFETY: `ram` is the mapping this process keeps (`Process::ram`,
        // which is never dropped: the process is leaked into the slot), so
        // the pointer stays valid for reads and writes of `size` bytes from
        // any thread until the process ends; the mapping is shared memory,
        // which tolerates the renderer's accesses racing with the guest's.
        let gpu = unsafe {
            Gpu::new(
                link.clone(),
                ram.as_ptr(),
                ram.size(),
                hub.clone(),
                gpu_cfg,
                Some(surface.clone()),
            )
        }
        .map_err(|e| format!("the GPU: {e}"))?;
        tracker.set_events(Some(Arc::new(ToRenderer(gpu.mem_events()))));
        Ok(Self { gpu, ram: ram.clone(), hub, tracker, cpu, link, protector, surface })
    }

    /// Ready for another title, as a new process would be: RAM zero, no
    /// mapping, no line asserted, the settings of this boot, the window of
    /// this boot.
    fn prepare(
        &self,
        settings: &Settings,
        surface: Arc<dyn SurfaceProvider>,
    ) -> Result<(), String> {
        self.surface.replace(surface, &self.gpu)?;
        self.ram.fill(0, 0, self.ram.size() as usize);
        self.cpu.clear();
        self.hub.lower_all();
        self.gpu.apply_settings(settings);
        self.gpu.set_show_fps(false);
        self.gpu.set_title_wide(None);
        self.gpu.set_paused(false);
        Ok(())
    }

    /// The CPU backend whose page protection write tracking uses from now on.
    pub(crate) fn set_protector(&self, protector: Option<Arc<dyn PageProtector>>) {
        *self.protector.0.write().unwrap_or_else(PoisonError::into_inner) = protector;
    }

    /// The title ends in the renderer, and what stays is put back as a new
    /// process has it. The guest CPU and the APU have stopped. An error says
    /// why no other title can boot.
    fn release(&self) -> Result<(), String> {
        // No vertical blank or alarm for a guest that is gone.
        self.gpu.set_paused(true);
        let stopped = self.gpu.title_stop();
        if stopped {
            self.gpu.save_caches();
        }
        self.link.attach(None);
        self.set_protector(None);
        // Every page open and untracked, as in a new tracker. The renderer
        // lets go of the pages first.
        let size = self.ram.size();
        self.tracker.set_dirty(0, size);
        self.tracker.reset();
        self.hub.lower_all();
        if stopped { Ok(()) } else { Err("the renderer did not stop its title in time".into()) }
    }
}

/// The page protection of the CPU backend that runs now, for write
/// tracking, which outlives it. Between boots there is none, and every page
/// is open.
#[derive(Default)]
struct ProtectorSlot(RwLock<Option<Arc<dyn PageProtector>>>);

impl PageProtector for ProtectorSlot {
    fn protect(&self, pa: u32, len: u32, access: Access) {
        if let Some(p) = self.0.read().unwrap_or_else(PoisonError::into_inner).as_ref() {
            p.protect(pa, len, access);
        }
    }
}

/// The window of the boot that runs now, for the renderer's presenter,
/// which was made with the first boot's.
struct SurfaceSlot(RwLock<Arc<dyn SurfaceProvider>>);

impl SurfaceSlot {
    fn current(&self) -> Arc<dyn SurfaceProvider> {
        self.0.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Takes `next`'s window: the presenter makes its surface again. The
    /// renderer's Vulkan instance has the first window's extensions, so
    /// one that needs others cannot be taken.
    fn replace(&self, next: Arc<dyn SurfaceProvider>, gpu: &Gpu) -> Result<(), String> {
        let current = self.current();
        if Arc::ptr_eq(&current, &next) {
            return Ok(());
        }
        let names = |p: &dyn SurfaceProvider| -> Vec<&'static CStr> {
            let mut v = p.instance_extensions();
            v.sort_unstable();
            v
        };
        if names(&*current) != names(&*next) {
            return Err(
                "the window needs other Vulkan extensions than this process's first one: a new process is needed"
                    .into(),
            );
        }
        *self.0.write().unwrap_or_else(PoisonError::into_inner) = next;
        gpu.presenter().reset_surface();
        Ok(())
    }
}

impl SurfaceProvider for SurfaceSlot {
    fn instance_extensions(&self) -> Vec<&'static CStr> {
        self.current().instance_extensions()
    }

    unsafe fn create_surface(&self, instance: VkInstance) -> Option<VkSurfaceKHR> {
        // SAFETY: the caller's promise about `instance` (the trait's
        // contract) is passed on unchanged; the provider of the moment has
        // the same instance extensions as the first (`replace`).
        unsafe { self.current().create_surface(instance) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::lock;

    /// Records what it was asked to protect.
    #[derive(Default)]
    struct Recorder(Mutex<Vec<(u32, u32, Access)>>);

    impl PageProtector for Recorder {
        fn protect(&self, pa: u32, len: u32, access: Access) {
            lock(&self.0).push((pa, len, access));
        }
    }

    #[test]
    fn page_protection_goes_to_the_backend_of_the_moment_and_to_none_between() {
        let slot = ProtectorSlot::default();
        slot.protect(0x1000, 0x1000, Access::Read);
        let first = Arc::new(Recorder::default());
        *slot.0.write().unwrap() = Some(first.clone());
        slot.protect(0x2000, 0x1000, Access::None);
        let second = Arc::new(Recorder::default());
        *slot.0.write().unwrap() = Some(second.clone());
        slot.protect(0x3000, 0x2000, Access::ReadWrite);
        assert_eq!(*lock(&first.0), [(0x2000, 0x1000, Access::None)]);
        assert_eq!(*lock(&second.0), [(0x3000, 0x2000, Access::ReadWrite)]);
    }
}

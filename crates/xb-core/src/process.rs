//! Per-boot ownership of the single active renderer and guest RAM slot.
//!
//! One title runs at a time in a process (`xb-gpu`'s "One active `Gpu` per
//! process"). A boot claims the slot ([`claim`]), allocates guest RAM of the
//! title's size, and builds [`Process`] ([`for_boot`]):
//!
//! - the [`Gpu`] and the guest RAM of the title's size;
//! - the interrupt hub the GPU drives; its kick wakes the machine through
//!   [`Link`];
//! - write tracking and the shared copy of the guest's page table, which the
//!   renderer reads on its hot paths, and [`Link`], the `GpuHost` that
//!   reaches the rest of the machine;
//! - a forwarder for the CPU backend's page protection.
//!
//! When the boot ends ([`Claim`]'s drop, after the guest CPU and the APU
//! have stopped), [`Process::release`] stops the title, saves its shader
//! caches, and breaks internal reference cycles; [`Gpu::shutdown`] then joins
//! all renderer threads and destroys the Vulkan device so no threads, GPU
//! memory, or guest RAM stay behind between titles. [`before_exit`] marks the
//! process as exiting so no further title boots.

use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use xb_gpu::{Gpu, GpuConfig};
use xb_mem::{Ram, WriteTracker};
use xb_types::irq::IrqHub;
use xb_types::mem::{Access, PageProtector};
use xb_types::settings::Settings;

use crate::machine::{CpuShared, Link, ToRenderer};

/// The renderer and guest-memory parts owned by an active boot.
pub(crate) struct Process {
    pub(crate) gpu: Gpu,
    /// The mapping the renderer was given. Declared after `gpu` so it
    /// outlives `gpu` on drop (and [`Claim::drop`] also calls
    /// [`Gpu::shutdown`] before releasing `Process`).
    pub(crate) ram: Ram,
    pub(crate) hub: Arc<IrqHub>,
    pub(crate) tracker: Arc<WriteTracker>,
    pub(crate) cpu: Arc<CpuShared>,
    pub(crate) link: Arc<Link>,
    protector: Arc<ProtectorSlot>,
}

/// The process-wide active-boot slot.
struct Slot {
    process: Option<Arc<Process>>,
    /// A boot holds the slot ([`Claim`]).
    claimed: bool,
    /// Why no title can boot in this process any more.
    spent: Option<String>,
}

static SLOT: Mutex<Slot> = Mutex::new(Slot { process: None, claimed: false, spent: None });

fn slot() -> std::sync::MutexGuard<'static, Slot> {
    SLOT.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The right to boot a title: one at a time in a process. Its drop stops the
/// title, saves caches, shuts down the renderer ([`Gpu::shutdown`]), and
/// releases the slot; the guest CPU and the APU must have stopped by then.
pub(crate) struct Claim(());

impl Drop for Claim {
    fn drop(&mut self) {
        let process = slot().process.take();
        if let Some(process) = process {
            if let Err(why) = process.release() {
                log::error!(target: "core", "{why}");
            }
            process.gpu.shutdown();
        }
        slot().claimed = false;
    }
}

/// Claims the process for a boot whose title needs `ram_size` bytes of RAM,
/// and allocates a fresh guest RAM mapping of that size.
///
/// # Errors
/// A title runs already, [`before_exit`] was called, or the RAM mapping
/// cannot be created.
pub(crate) fn claim(ram_size: u32) -> Result<(Claim, Ram), String> {
    let mut slot = slot();
    if slot.claimed {
        return Err("a title is already running in this process".into());
    }
    if let Some(why) = &slot.spent {
        return Err(format!("{why}: a new process is needed"));
    }
    let ram = Ram::new(ram_size).map_err(|e| format!("cannot create guest RAM: {e}"))?;
    slot.claimed = true;
    Ok((Claim(()), ram))
}

/// Builds the renderer and its shared machine state for a boot, on the
/// guest-CPU thread. `ram` is what [`claim`] gave.
pub(crate) fn for_boot(
    ram: &Ram,
    settings: &Settings,
    cache_dir: &Path,
) -> Result<Arc<Process>, String> {
    let process = Arc::new(Process::new(ram, settings, cache_dir)?);
    slot().process = Some(Arc::clone(&process));
    Ok(process)
}

/// Marks the process as exiting so no further title can boot in it, and
/// shuts down any lingering renderer if one is held. Call after the last
/// [`crate::Core`] has shut down. Does nothing while a title runs.
pub fn before_exit() {
    let process = {
        let mut slot = slot();
        if slot.claimed {
            log::warn!(target: "core", "a title still runs: the renderer is left as it is");
            return;
        }
        slot.spent = Some("the renderer was stopped for the process's exit".into());
        slot.process.take()
    };
    if let Some(process) = process {
        process.gpu.shutdown();
    }
}

impl Process {
    /// Creates the renderer and the shared memory/tracking state for a boot.
    fn new(ram: &Ram, settings: &Settings, cache_dir: &Path) -> Result<Self, String> {
        let protector = Arc::new(ProtectorSlot::default());
        let tracker = Arc::new(WriteTracker::new(ram.size(), protector.clone()));
        let cpu = Arc::new(CpuShared::new());
        let link = Arc::new(Link::new(ram.clone(), tracker.clone(), cpu.clone()));
        let hub = Arc::new(IrqHub::new());
        hub.set_kick(Box::new({
            let link = link.clone();
            move || xb_gpu::GpuHost::kick(&*link)
        }));
        let mut gpu_cfg = GpuConfig::from_settings(settings, cache_dir);
        // The front end shows the frame rate.
        gpu_cfg.show_fps = false;
        // SAFETY: `ram` is kept in `Process::ram` (declared after `gpu` so
        // `gpu` drops first, and `Claim::drop` also runs `Gpu::shutdown`
        // before releasing `Process`), so the pointer stays valid for reads
        // and writes of `size` bytes from any thread until `Gpu::shutdown`
        // completes; the mapping is shared memory, which tolerates the
        // renderer's accesses racing with the guest's.
        let gpu = unsafe {
            Gpu::new(
                link.clone(),
                ram.as_ptr(),
                ram.size(),
                hub.clone(),
                gpu_cfg,
                // No window: the front end takes the pictures
                // (`Gpu::shared_picture`, `Gpu::read_picture`).
                None,
            )
        }
        .map_err(|e| format!("the GPU: {e}"))?;
        tracker.set_events(Some(Arc::new(ToRenderer(gpu.mem_events()))));
        Ok(Self { gpu, ram: ram.clone(), hub, tracker, cpu, link, protector })
    }

    /// The CPU backend whose page protection write tracking uses from now on.
    pub(crate) fn set_protector(&self, protector: Option<Arc<dyn PageProtector>>) {
        *self.protector.0.write().unwrap_or_else(PoisonError::into_inner) = protector;
    }

    /// Ends the title in the renderer, saves its caches, detaches the machine
    /// links, and breaks internal `Arc` cycles so `Process` drops cleanly once
    /// `Gpu::shutdown` completes. The guest CPU and the APU have stopped.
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
        // Break `EngineShared -> Link -> WriteTracker -> MemEvents -> EngineShared`
        // and `IrqHub -> kick -> Link` cycles so all process memory is freed.
        self.tracker.set_events(None);
        self.hub.lower_all();
        self.hub.set_kick(Box::new(|| {}));
        if stopped { Ok(()) } else { Err("the renderer did not stop its title in time".into()) }
    }
}

/// The page protection of the CPU backend that runs now, for write
/// tracking. Between boots there is none, and every page is open.
#[derive(Default)]
struct ProtectorSlot(RwLock<Option<Arc<dyn PageProtector>>>);

impl PageProtector for ProtectorSlot {
    fn protect(&self, pa: u32, len: u32, access: Access) {
        if let Some(p) = self.0.read().unwrap_or_else(PoisonError::into_inner).as_ref() {
            p.protect(pa, len, access);
        }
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

    #[test]
    fn process_is_released_and_dropped_when_claim_ends() {
        let cache =
            std::env::temp_dir().join(format!("xb-core-process-drop-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache);
        let settings = Settings::default();

        // First boot (64 MiB): create Process, drop Claim, verify Arc<Process>
        // drops completely (no Arc cycle) and the slot is free.
        let weak = {
            let (claim, ram) = claim(64 << 20).expect("first claim");
            let process = for_boot(&ram, &settings, &cache).expect("first for_boot");
            let weak = Arc::downgrade(&process);
            drop(process);
            drop(claim);
            weak
        };
        assert!(weak.upgrade().is_none(), "Process leaked after Claim::drop");

        // Second boot with a different RAM size (128 MiB) succeeds in the same process.
        let weak2 = {
            let (claim, ram) = claim(128 << 20).expect("second claim with 128 MiB");
            assert_eq!(ram.size(), 128 << 20);
            let process = for_boot(&ram, &settings, &cache).expect("second for_boot");
            let weak = Arc::downgrade(&process);
            drop(process);
            drop(claim);
            weak
        };
        assert!(weak2.upgrade().is_none(), "second Process leaked after Claim::drop");

        let _ = std::fs::remove_dir_all(&cache);
    }
}

//! The guest's address space as the translator enforces it.
//!
//! Three things decide what the guest may do with a page of RAM mapped at a
//! virtual address, and the host protection of that view is the most
//! restrictive of them:
//!
//! * the access the kernel's page table gave the mapping (`Mapper::map`);
//! * the restriction write tracking put on the physical page
//!   (`PageProtector::protect`), which applies to every view of it;
//! * the translator's own write protection of physical pages that hold
//!   translated code (see `cache`).
//!
//! The bookkeeping is a flat page table, and for each physical page the list
//! of virtual pages showing it. It sits behind a mutex because the protector
//! is called from other threads; the guest-CPU thread is the only one that
//! changes mappings.

use std::os::fd::BorrowedFd;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use xb_cpu::{Access, PageProtector};

use crate::host::GuestSpace;

const PAGE: u32 = 4096;
const PAGES: usize = 1 << 20;

/// One entry of the flat page table: the physical page number in the high 20
/// bits, flags in the low 12.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Pte(u32);

impl Pte {
    const VALID: u32 = 1;
    const READ: u32 = 2;
    const WRITE: u32 = 4;
    const MMIO: u32 = 8;

    fn ram(pa: u32, access: Access) -> Self {
        let f = match access {
            Access::None => 0,
            Access::Read => Self::READ,
            Access::ReadWrite => Self::READ | Self::WRITE,
        };
        Self(pa & !0xFFF | Self::VALID | f)
    }

    /// Whether the page is device registers.
    pub(crate) fn is_mmio(self) -> bool {
        self.0 & Self::MMIO != 0
    }

    /// Whether the page is RAM.
    pub(crate) fn is_ram(self) -> bool {
        self.0 & (Self::VALID | Self::MMIO) == Self::VALID
    }

    /// Physical address of the page.
    pub(crate) fn pa(self) -> u32 {
        self.0 & !0xFFF
    }

    /// The access the mapping itself allows.
    pub(crate) fn access(self) -> Access {
        if self.0 & Self::WRITE != 0 {
            Access::ReadWrite
        } else if self.0 & Self::READ != 0 {
            Access::Read
        } else {
            Access::None
        }
    }
}

fn rank(a: Access) -> u8 {
    match a {
        Access::None => 0,
        Access::Read => 1,
        Access::ReadWrite => 2,
    }
}

fn unrank(r: u8) -> Access {
    match r {
        0 => Access::None,
        1 => Access::Read,
        _ => Access::ReadWrite,
    }
}

/// Per-physical-page state.
#[derive(Clone, Default)]
struct Phys {
    /// Virtual page numbers that show this page, paired with the host
    /// protection [`rank`] currently applied to that view.
    views: Vec<(u32, u8)>,
    /// Write tracking's restriction, as a [`rank`] (2: none).
    tracker: u8,
    /// The page holds translated code and is write protected for it.
    code: bool,
}

struct State {
    phys: Vec<Phys>,
}

impl State {
    fn effective(&self, pte: Pte) -> Access {
        let p = &self.phys[(pte.pa() / PAGE) as usize];
        let mut r = rank(pte.access()).min(p.tracker);
        if p.code {
            r = r.min(1);
        }
        unrank(r)
    }

    fn drop_view(&mut self, pte_tbl: &[AtomicU32], vpn: u32) {
        let old = Pte(pte_tbl[vpn as usize].load(Ordering::Relaxed));
        if old.is_ram() {
            let views = &mut self.phys[(old.pa() / PAGE) as usize].views;
            if let Some(i) = views.iter().position(|&(v, _)| v == vpn) {
                views.swap_remove(i);
            }
        }
        pte_tbl[vpn as usize].store(0, Ordering::Release);
    }
}

/// What the translator knows about one guest virtual page.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PageInfo {
    /// The mapping.
    pub(crate) pte: Pte,
    /// What the mapping and write tracking allow, leaving the translator's
    /// own code protection aside.
    pub(crate) allowed: Access,
    /// Whether the physical page is write protected for translated code.
    pub(crate) code: bool,
}

/// The guest address space: reservation, RAM views and their protection.
pub(crate) struct Memory {
    space: GuestSpace,
    pte: Box<[AtomicU32]>,
    state: Mutex<State>,
    /// Faulting virtual page during a write-tracking store fault (`u32::MAX`
    /// when none), so opening a clean page only `mprotect`s the faulting view.
    fault_vpn: AtomicU32,
}

impl Memory {
    /// Reserves the address space for a guest with the given RAM.
    pub(crate) fn new(
        ram_fd: BorrowedFd<'_>,
        ram_size: u32,
        try_zero_base: bool,
    ) -> Result<Self, String> {
        let space = GuestSpace::new(ram_fd, ram_size, try_zero_base)?;
        let mut pte = Vec::with_capacity(PAGES);
        pte.resize_with(PAGES, || AtomicU32::new(0));
        let state = State {
            phys: vec![
                Phys { views: Vec::new(), tracker: 2, code: false };
                (ram_size / PAGE) as usize
            ],
        };
        Ok(Self {
            space,
            pte: pte.into_boxed_slice(),
            state: Mutex::new(state),
            fault_vpn: AtomicU32::new(u32::MAX),
        })
    }

    pub(crate) fn set_fault_vpn(&self, vpn: Option<u32>) {
        self.fault_vpn.store(vpn.unwrap_or(u32::MAX), Ordering::Relaxed);
    }

    /// Opens a single view that was left read-only while its physical page was
    /// lazily opened through another view. Returns `true` if the view was
    /// upgraded so the faulting store can retry.
    pub(crate) fn open_view_if_lazy(&self, va: u32) -> bool {
        let vpn = va / PAGE;
        let mut s = self.lock();
        let pte = Pte(self.pte[vpn as usize].load(Ordering::Relaxed));
        if !pte.is_ram() {
            return false;
        }
        let eff_r = rank(s.effective(pte));
        if eff_r < 2 {
            return false;
        }
        let ppn = (pte.pa() / PAGE) as usize;
        let Some((_, hr)) = s.phys[ppn].views.iter_mut().find(|(v, _)| *v == vpn) else {
            return false;
        };
        if *hr >= eff_r {
            return false;
        }
        *hr = eff_r;
        self.space.protect(vpn * PAGE, PAGE as usize, unrank(eff_r));
        true
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Host address of guest address 0.
    pub(crate) fn base(&self) -> usize {
        self.space.base()
    }

    /// Size of RAM.
    pub(crate) fn ram_size(&self) -> u32 {
        self.space.ram_size()
    }

    /// The guest address a faulting host address stands for.
    pub(crate) fn guest_of(&self, host: usize) -> Option<u32> {
        self.space.guest_of(host)
    }

    /// See `Mapper::map`.
    pub(crate) fn map(&self, va: u32, pa: u32, len: u32, access: Access) {
        if !self.check(va, len) {
            return;
        }
        if pa & 0xFFF != 0 || u64::from(pa) + u64::from(len) > u64::from(self.ram_size()) {
            log::error!(target: "cpu", "map of {va:#010x}+{len:#x} to physical {pa:#010x}: outside RAM");
            return;
        }
        let mut s = self.lock();
        if let Err(e) = self.space.map(va, pa, len, access) {
            log::error!(target: "cpu", "map of {va:#010x}+{len:#x}: {e}");
            return;
        }
        for i in 0..len / PAGE {
            let vpn = va / PAGE + i;
            s.drop_view(&self.pte, vpn);
            let pte = Pte::ram(pa + i * PAGE, access);
            self.pte[vpn as usize].store(pte.0, Ordering::Release);
            let hr = rank(s.effective(pte)).min(rank(access));
            s.phys[(pte.pa() / PAGE) as usize].views.push((vpn, hr));
        }
        // Pages that write tracking or translated code restrict further.
        let mut run: Option<(u32, u32, Access)> = None;
        for i in 0..len / PAGE {
            let vpn = va / PAGE + i;
            let eff = s.effective(Pte(self.pte[vpn as usize].load(Ordering::Relaxed)));
            let differs = rank(eff) < rank(access);
            match run {
                Some((start, n, a)) if differs && a == eff && start + n == vpn => {
                    run = Some((start, n + 1, a));
                }
                _ => {
                    if let Some((start, n, a)) = run.take() {
                        self.space.protect(start * PAGE, (n * PAGE) as usize, a);
                    }
                    if differs {
                        run = Some((vpn, 1, eff));
                    }
                }
            }
        }
        if let Some((start, n, a)) = run {
            self.space.protect(start * PAGE, (n * PAGE) as usize, a);
        }
    }

    /// See `Mapper::map_mmio`.
    pub(crate) fn map_mmio(&self, va: u32, pa: u32, len: u32) {
        if !self.check(va, len) {
            return;
        }
        let mut s = self.lock();
        if let Err(e) = self.space.unmap(va, len) {
            log::error!(target: "cpu", "map_mmio of {va:#010x}+{len:#x}: {e}");
            return;
        }
        for i in 0..len / PAGE {
            let vpn = va / PAGE + i;
            s.drop_view(&self.pte, vpn);
            self.pte[vpn as usize].store(
                (pa.wrapping_add(i * PAGE) & !0xFFF) | Pte::VALID | Pte::MMIO,
                Ordering::Release,
            );
        }
    }

    /// See `Mapper::unmap`.
    pub(crate) fn unmap(&self, va: u32, len: u32) {
        if !self.check(va, len) {
            return;
        }
        let mut s = self.lock();
        if let Err(e) = self.space.unmap(va, len) {
            log::error!(target: "cpu", "unmap of {va:#010x}+{len:#x}: {e}");
            return;
        }
        for i in 0..len / PAGE {
            s.drop_view(&self.pte, va / PAGE + i);
        }
    }

    fn check(&self, va: u32, len: u32) -> bool {
        let ok = va & 0xFFF == 0 && len & 0xFFF == 0 && u64::from(va) + u64::from(len) <= 1 << 32;
        if !ok {
            log::error!(target: "cpu", "bad guest range {va:#010x}+{len:#x}");
        }
        ok && len != 0
    }

    /// The mapping of the page holding `va`.
    #[inline]
    pub(crate) fn pte(&self, va: u32) -> Pte {
        Pte(self.pte[(va / PAGE) as usize].load(Ordering::Acquire))
    }

    /// Everything about the page holding `va`.
    pub(crate) fn info(&self, va: u32) -> PageInfo {
        let s = self.lock();
        let pte = Pte(self.pte[(va / PAGE) as usize].load(Ordering::Relaxed));
        if !pte.is_ram() {
            return PageInfo { pte, allowed: Access::None, code: false };
        }
        let p = &s.phys[(pte.pa() / PAGE) as usize];
        PageInfo { pte, allowed: unrank(rank(pte.access()).min(p.tracker)), code: p.code }
    }

    /// Sets or clears the translator's write protection of a physical page.
    pub(crate) fn set_code(&self, pa: u32, on: bool) {
        let mut s = self.lock();
        let idx = (pa / PAGE) as usize;
        if idx >= s.phys.len() || s.phys[idx].code == on {
            return;
        }
        s.phys[idx].code = on;
        self.reprotect(&mut s, idx as u32, 1);
    }

    /// Applies the effective protection to every view of physical pages
    /// `[first, first + n)` whose current host protection differs, in as few
    /// calls as their layout allows.
    fn reprotect(&self, s: &mut State, first: u32, n: u32) {
        let mut todo: Vec<(u32, Access)> = Vec::new();
        for ppn in first..first + n {
            let p = &mut s.phys[ppn as usize];
            let tracker = p.tracker;
            let code = p.code;
            for &mut (vpn, ref mut hr) in &mut p.views {
                let pte = Pte(self.pte[vpn as usize].load(Ordering::Relaxed));
                let mut r = rank(pte.access()).min(tracker);
                if code {
                    r = r.min(1);
                }
                if *hr != r {
                    *hr = r;
                    todo.push((vpn, unrank(r)));
                }
            }
        }
        if todo.is_empty() {
            return;
        }
        if todo.len() == 1 {
            self.space.protect(todo[0].0 * PAGE, PAGE as usize, todo[0].1);
            return;
        }
        todo.sort_unstable_by_key(|&(vpn, _)| vpn);
        let mut i = 0;
        while i < todo.len() {
            let (start, a) = todo[i];
            let mut j = i + 1;
            while j < todo.len() && todo[j].1 == a && todo[j].0 == start + (j - i) as u32 {
                j += 1;
            }
            self.space.protect(start * PAGE, (j - i) * PAGE as usize, a);
            i = j;
        }
    }

    /// Opens only the faulting virtual view `[fault_vpn, fault_vpn + n)` for
    /// physical pages `[first, first + n)`, leaving sibling views read-only
    /// until written through (cuts write-fault and rearm `mprotect`s by 3-4x).
    fn reprotect_fault_view(&self, s: &mut State, first: u32, n: u32, fault_vpn: u32) -> bool {
        let p0 = Pte(self.pte[fault_vpn as usize].load(Ordering::Relaxed));
        if !p0.is_ram() || p0.pa() / PAGE != first {
            return false;
        }
        let mut run_start = None;
        let mut run_len = 0u32;
        for i in 0..n {
            let ppn = first + i;
            let vpn = fault_vpn.wrapping_add(i);
            let pte = Pte(self.pte[vpn as usize].load(Ordering::Relaxed));
            if !pte.is_ram() || pte.pa() / PAGE != ppn {
                break;
            }
            let p = &mut s.phys[ppn as usize];
            let mut r = rank(pte.access()).min(p.tracker);
            if p.code {
                r = r.min(1);
            }
            if r == 2
                && let Some((_, hr)) = p.views.iter_mut().find(|(v, _)| *v == vpn)
                && *hr < 2
            {
                *hr = 2;
                if run_start.is_none() {
                    run_start = Some(vpn);
                    run_len = 1;
                } else if run_start.unwrap() + run_len == vpn {
                    run_len += 1;
                } else {
                    self.space.protect(
                        run_start.unwrap() * PAGE,
                        (run_len * PAGE) as usize,
                        Access::ReadWrite,
                    );
                    run_start = Some(vpn);
                    run_len = 1;
                }
            }
        }
        if let Some(start) = run_start {
            self.space.protect(start * PAGE, (run_len * PAGE) as usize, Access::ReadWrite);
        }
        true
    }

    /// Copies guest RAM at virtual `va` into `buf`, page by page through the
    /// page table and the host's view (so host protections do not matter).
    /// Returns how many bytes were readable before a page that is not RAM.
    pub(crate) fn read(&self, va: u32, buf: &mut [u8]) -> usize {
        let mut done = 0;
        while done < buf.len() {
            let at = va.wrapping_add(done as u32);
            let pte = self.pte(at);
            if !pte.is_ram() {
                break;
            }
            let off = at & 0xFFF;
            let n = (buf.len() - done).min((PAGE - off) as usize);
            // SAFETY: the page is inside RAM (checked when it was mapped) and
            // the host view covers all of RAM.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.space.phys().add((pte.pa() + off) as usize),
                    buf[done..].as_mut_ptr(),
                    n,
                );
            }
            done += n;
        }
        done
    }

    /// Copies `data` to physical address `pa` (inside one page of RAM).
    pub(crate) fn write_phys(&self, pa: u32, data: &[u8]) {
        debug_assert!(u64::from(pa) + data.len() as u64 <= u64::from(self.ram_size()));
        // SAFETY: the caller got `pa` from a RAM page table entry, and the
        // host view covers all of RAM.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.space.phys().add(pa as usize),
                data.len(),
            );
        }
    }
}

impl PageProtector for Memory {
    fn protect(&self, pa: u32, len: u32, access: Access) {
        let end = u64::from(pa) + u64::from(len);
        if pa & 0xFFF != 0 || len & 0xFFF != 0 || end > u64::from(self.ram_size()) {
            log::error!(target: "cpu", "protect of physical {pa:#010x}+{len:#x}: bad range");
            return;
        }
        let mut s = self.lock();
        let first = pa / PAGE;
        let n = len / PAGE;
        let r = rank(access);
        let fv = self.fault_vpn.load(Ordering::Relaxed);
        let lazy_open = r == 2 && fv != u32::MAX;
        // Runs of pages whose state changes are applied together.
        let mut start = None;
        let mut all_from_read = true;
        for ppn in first..=first + n {
            let changes = ppn < first + n && s.phys[ppn as usize].tracker != r;
            if changes {
                if s.phys[ppn as usize].tracker != 1 {
                    all_from_read = false;
                }
                s.phys[ppn as usize].tracker = r;
                start.get_or_insert(ppn);
            } else if let Some(b) = start.take() {
                let len_pages = ppn - b;
                if !(lazy_open
                    && all_from_read
                    && b == first
                    && self.reprotect_fault_view(&mut s, b, len_pages, fv))
                {
                    self.reprotect(&mut s, b, len_pages);
                }
                all_from_read = true;
            }
        }
    }
}

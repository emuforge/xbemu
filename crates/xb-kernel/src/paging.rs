//! Memory that a title maps itself, in page tables of its own.
//!
//! Few titles do, and the processor needs no help with it where it follows
//! the title's page directory ([`xb_cpu::TitleTables`]). But the kernel and the
//! renderer read guest memory by its address as well: Hitman 2 passes the
//! kernel strings in its view of RAM at `0x8800_0000`, and Fable's are in
//! memory that its pager maps. So what the title wrote is applied to the
//! kernel's own table, as the reference does it:
//!
//! * when a kernel call touches a page that the kernel has no mapping for.
//!   The call then runs again;
//! * from then on, at each kernel call of a title that has entries of its
//!   own: it may have changed them since, and no one is told. Only the
//!   entries that changed are applied. Other titles never come here.
//!
//! Fable loads its pages when they are touched, in a page fault handler that
//! it puts in the IDT. For a kernel call's access (it reads files into such
//! memory) the kernel does what the processor would, and the handler returns
//! to the call.
//!
//! # Who does the processor's part
//!
//! With KVM the processor uses the tables that a title edits. It walks them
//! and runs the title's handler for the title's own accesses.
//!
//! The other backends have no such tables. The kernel keeps a page directory
//! and an IDT in guest memory for a title to find ([`KeptTables`]), and does
//! the rest as the reference does. It applies what changed when the title
//! flushes its TLB ([`xb_cpu::Exit::TlbFlush`]) and when it touches a page
//! that is not mapped, as the processor would walk the tables then. If the
//! page is in none, it runs the title's handler. That one may go on to the
//! handler it replaced, the kernel's, which raises the exception.

use std::collections::BTreeMap;
use std::sync::Arc;

use xb_cpu::{Access, TitleTables, eflags};
use xb_mem::Ram;
use xb_types::{CONTIG_WINDOW, PAGE_SIZE};

use crate::kernel::{Kernel, ORD_GATE, ORD_PAGE_FAULT, TRAP_VA};

/// Virtual base of the kernel's self-mapped page table window (PTEs at
/// `0xC000_0000`, PDEs at `0xC030_0000`).
pub const SELFMAP_VA: u32 = 0xC000_0000;
/// Size of the self-mapped page table window (4 MiB).
pub const SELFMAP_SIZE: u32 = 0x0040_0000;
/// First PDE entry index inside the self-map (`0xC030_0000` in 4-byte entries).
const SELFMAP_DIR: u32 = 0x000C_0000;
/// 4 KiB page-table entry flags: present, writable, user, accessed, dirty.
const ENTRY_4K: u32 = 0x067;
/// 4 MiB page-directory entry flags: present, writable, accessed, dirty, 4 MiB, global.
const ENTRY_4M: u32 = 0x1E3;

/// Computes synthetic page-table or page-directory entry `n` inside the
/// self-mapped window at [`SELFMAP_VA`] from the live RAM mappings.
///
/// `ram_page(p)` returns `Some((pa, writable))` when guest page `p` (`va >> 12`)
/// maps RAM, or `None` when unmapped or MMIO. RAM at `0x8000_0000..0x8000_0000 + ram_size`
/// is reported as 4 MiB large-page PDEs, matching the retail Xbox kernel
/// (Xbox Music Mixer ring-3 decoder checks).
#[must_use]
pub fn selfmap_entry(ram_size: u32, n: u32, ram_page: impl Fn(u32) -> Option<(u32, bool)>) -> u32 {
    let ram_view = |va: u32| va >= CONTIG_WINDOW && va - CONTIG_WINDOW < ram_size;
    if n.wrapping_sub(SELFMAP_DIR) < 1024 {
        let i = n - SELFMAP_DIR;
        let va = i << 22;
        if i == SELFMAP_VA >> 22 {
            return ENTRY_4K & !0x4; // supervisor self-map PDE
        }
        if ram_view(va) {
            return (va - CONTIG_WINDOW) | ENTRY_4M;
        }
        let first = va / PAGE_SIZE;
        if (first..first + 1024).any(|p| ram_page(p).is_some()) {
            return ENTRY_4K;
        }
        return 0;
    }
    let va = n.wrapping_mul(PAGE_SIZE);
    if ram_view(va) {
        return 0;
    }
    ram_page(n).map_or(0, |(pa, writable)| pa | if writable { ENTRY_4K } else { ENTRY_4K & !0x2 })
}

/// Reads `size` bytes (1..=4) at byte offset `off` inside the [`SELFMAP_VA`]
/// self-mapped page table window.
#[must_use]
pub fn selfmap_read(
    ram_size: u32,
    off: u32,
    size: u8,
    ram_page: impl Fn(u32) -> Option<(u32, bool)>,
) -> u32 {
    let mut v = 0u32;
    for b in 0..u32::from(size.min(4)) {
        let at = off.wrapping_add(b);
        if at >= SELFMAP_SIZE {
            break;
        }
        let entry = selfmap_entry(ram_size, at / 4, &ram_page);
        v |= ((entry >> (8 * (at % 4))) & 0xFF) << (8 * b);
    }
    v
}

const PRESENT: u32 = 1 << 0;
const WRITE: u32 = 1 << 1;
/// The accessed and dirty bits, which the processor sets by itself.
const USED: u32 = 0x60;
const LARGE: u32 = 1 << 7;
/// What a directory entry maps.
const SPAN: u32 = 1 << 22;

/// A page table's entries as they were applied.
type Table = Box<[u32; 1024]>;

/// What of a title's own page tables is applied.
#[derive(Default)]
pub(crate) struct Paging {
    edited: Option<Arc<dyn TitleTables>>,
    /// The kernel keeps the tables and does the processor's part.
    kept: bool,
    /// CR2 for the title's page fault handler, which runs next.
    pub(crate) fault_address: Option<u32>,
    /// The address of the last fault that went to it.
    last_fault: u32,
    /// The title's directory entries, by index, and the table of one that
    /// names one.
    entries: BTreeMap<u32, (u32, Option<Table>)>,
}

impl Paging {
    pub(crate) fn new(edited: Option<Arc<dyn TitleTables>>) -> Self {
        Self { edited, ..Self::default() }
    }
}

const fn access_of(entry: u32) -> Access {
    if entry & WRITE != 0 { Access::ReadWrite } else { Access::Read }
}

impl Kernel {
    /// Whether the title changed the processor's own tables, which a
    /// savestate does not hold.
    #[must_use]
    pub fn tables_edited(&self) -> bool {
        self.paging.edited.as_ref().is_some_and(|t| t.are_edited())
    }

    /// At a kernel call: the title may have changed its tables.
    pub(crate) fn paging_refresh(&mut self) {
        if !self.paging.entries.is_empty() {
            self.paging_sync();
        }
    }

    /// A page without a mapping was touched at `va`. Whether the title's own
    /// tables have it, which the kernel then knows.
    pub(crate) fn paging_fault(&mut self, va: u32) -> bool {
        if self.gm.mapped(va) {
            return false;
        }
        self.paging_sync();
        self.gm.mapped(va)
    }

    /// Makes the tables that a title finds, for a backend that has none.
    pub(crate) fn paging_keep_tables(&mut self, idt_va: u32) {
        let tables = KeptTables { ram: self.gm.ram().clone(), idt_pa: idt_va & !CONTIG_WINDOW };
        for i in 0..1024 {
            let entry = tables.window_entry(i).unwrap_or(0);
            tables.ram.write(DIRECTORY_PA + 4 * i, &entry.to_le_bytes());
        }
        for v in 0..256 {
            tables.ram.write(tables.idt_pa + 8 * v, &KeptTables::gate(v));
        }
        self.paging = Paging { kept: true, ..Paging::new(Some(Arc::new(tables))) };
        self.gm.map_mmio(SELFMAP_VA, SELFMAP_VA, SELFMAP_SIZE);
    }

    /// Reclaims any blank RAM pages saved in `0xC000_0000..0xC040_0000` by an
    /// older build and restores the live MMIO self-map view after loading a
    /// savestate (unless the title owns PDE `0x300`).
    pub(crate) fn paging_restore_selfmap(&mut self) {
        if !self.paging.kept {
            return;
        }
        let title_owns =
            self.paging.edited.as_ref().and_then(|t| t.directory_entry(SELFMAP_VA >> 22)).is_some();
        if title_owns {
            return;
        }
        for va in (SELFMAP_VA..SELFMAP_VA + SELFMAP_SIZE).step_by(PAGE_SIZE as usize) {
            let e = self.gm.space.entry(va);
            if e.is_ram() {
                self.gm.free_at(va, PAGE_SIZE);
            }
            if !self.gm.space.entry(va).is_mmio() {
                self.gm.map_mmio(va, va, PAGE_SIZE);
            }
        }
    }

    /// The title's own access to `va` faulted. Whether the kernel did what
    /// the processor does, so that it goes on: with the page that its tables
    /// have, or in its page fault handler.
    pub(crate) fn paging_guest_fault(&mut self, va: u32, error_code: u32) -> bool {
        // Where the processor does it, this fault has been to the handler.
        self.paging.kept && (self.paging_fault(va) || self.paging_handler(va, error_code & 3))
    }

    /// The title's page fault handler went on to the one it replaced: the
    /// fault is taken back off the stack and raised where it was.
    pub(crate) fn paging_passed_on(&mut self) {
        let esp = self.esp();
        let word = |i: u32| self.gm.r32(esp.wrapping_add(4 * i));
        let (Ok(code), Ok(eip), Ok(_), Ok(flags)) = (word(0), word(1), word(2), word(3)) else {
            return self.request_stop(format!("a page fault with no frame (esp {esp:08x})"));
        };
        self.set_esp(esp.wrapping_add(16));
        self.set_eip(eip);
        self.frame.regs.eflags = flags | eflags::FIXED;
        self.raise(14, code, self.paging.last_fault);
    }

    /// `va` faulted with this error code, and no table has it: the title's
    /// page fault handler runs, if it has one. It returns to the access,
    /// which is made again. A kernel call's is the whole call.
    pub(crate) fn paging_handler(&mut self, va: u32, error_code: u32) -> bool {
        let handler = self.paging.edited.as_ref().and_then(|t| t.page_fault_handler());
        let Some(handler) = handler else { return false };
        // As an interrupt gate in ring 0: EFLAGS, CS, EIP and the error code
        // (bit 0: the page is there and forbids it, bit 1: a store).
        let esp = self.esp().wrapping_sub(16);
        let frame = [error_code, self.eip(), 0x08, self.frame.regs.eflags];
        let bytes: Vec<u8> = frame.iter().flat_map(|w| w.to_le_bytes()).collect();
        if self.gm.write(esp, &bytes).is_err() {
            return false;
        }
        self.set_esp(esp);
        self.set_eip(handler);
        self.frame.regs.eflags &= !eflags::IF;
        self.paging.fault_address = Some(va);
        self.paging.last_fault = va;
        true
    }

    /// Applies what the title changed in its directory and tables.
    pub(crate) fn paging_sync(&mut self) {
        let Some(tables) = self.paging.edited.clone() else { return };
        for i in 0..1024 {
            let now = tables.directory_entry(i).map_or(0, |e| e & !USED);
            let old = self.paging.entries.get(&i).map_or(0, |e| e.0);
            if now != old {
                self.paging_drop(i);
                if now != 0 {
                    log::debug!(target: "kernel", "paging: the title's entry for {:08x} is {now:08x}", i * SPAN);
                    self.paging_add(i, now);
                }
            }
            if now != 0 {
                self.paging_sync_table(i);
            }
        }
    }

    /// Directory entry `i` is not what it was: what it mapped is gone.
    fn paging_drop(&mut self, i: u32) {
        match self.paging.entries.remove(&i) {
            Some((_, Some(table))) => {
                let used = (0..).zip(table.iter()).filter(|(_, e)| **e & PRESENT != 0);
                for (j, _) in used {
                    self.gm.unmap_title(i * SPAN + j * PAGE_SIZE, PAGE_SIZE);
                }
            }
            Some((entry, None)) if entry & LARGE != 0 => self.gm.unmap_title(i * SPAN, SPAN),
            _ => {}
        }
        if self.paging.kept && i == SELFMAP_VA >> 22 {
            self.gm.map_mmio(SELFMAP_VA, SELFMAP_VA, SELFMAP_SIZE);
        }
    }

    /// Directory entry `i` is the title's `entry` now.
    fn paging_add(&mut self, i: u32, entry: u32) {
        if self.paging.kept && i == SELFMAP_VA >> 22 {
            // Yield the synthetic MMIO self-map window while the title owns PDE 0x300.
            self.gm.unmap_window(SELFMAP_VA, SELFMAP_SIZE);
        }
        let pa = entry & !(PAGE_SIZE - 1);
        let mut table = None;
        if entry & LARGE != 0 {
            // A view of RAM like the windows: it holds no page in place.
            self.gm.map_title(i * SPAN, entry & !(SPAN - 1), SPAN, access_of(entry), false);
        } else if pa != DIRECTORY_PA || self.paging.kept {
            // A table. The directory named as one is a view of the tables
            // (Fable's). Where the processor has its own, only it sees that
            // one, and the kernel has no use for the view.
            table = Some(Box::new([0; 1024]));
        }
        self.paging.entries.insert(i, (entry, table));
    }

    /// Applies what changed in the table that directory entry `i` names.
    fn paging_sync_table(&mut self, i: u32) {
        let Some((entry, Some(table))) = self.paging.entries.get_mut(&i) else { return };
        let (entry, mut applied) = (*entry, std::mem::replace(table, Box::new([0; 1024])));
        let mut bytes = [0u8; PAGE_SIZE as usize];
        if self.gm.ram().read(entry & !(PAGE_SIZE - 1), &mut bytes) {
            let (words, _) = bytes.as_chunks::<4>();
            for ((j, word), was) in (0..).zip(words).zip(applied.iter_mut()) {
                let now = u32::from_le_bytes(*word) & !USED;
                if now == *was {
                    continue;
                }
                let va = i * SPAN + j * PAGE_SIZE;
                if *was & PRESENT != 0 {
                    self.gm.unmap_title(va, PAGE_SIZE);
                }
                if now & PRESENT != 0 {
                    let access = access_of(now & entry);
                    self.gm.map_title(va, now & !(PAGE_SIZE - 1), PAGE_SIZE, access, true);
                }
                *was = now;
            }
        }
        if let Some((_, table)) = self.paging.entries.get_mut(&i) {
            *table = Some(applied);
        }
    }
}

/// Where the page directory that CR3 names is in RAM: in the 64 KiB at its
/// start, which the kernel hands out to nobody.
pub(crate) const DIRECTORY_PA: u32 = 0xF000;

/// The directory and the IDT in guest memory, for the backends that have no
/// tables of their own. An older savestate has zeros there, which are entries
/// and gates that are not present: the title's neither.
struct KeptTables {
    ram: Ram,
    idt_pa: u32,
}

impl KeptTables {
    /// The directory entry at `i` that maps RAM in the window at
    /// `0x8000_0000`, as the reference has them: present, writable, accessed,
    /// dirty, 4 MiB, global. The kernel maps that window itself. Hitman 2
    /// copies the entries.
    fn window_entry(&self, i: u32) -> Option<u32> {
        let pa = i.checked_sub(CONTIG_WINDOW / SPAN)?.checked_mul(SPAN)?;
        (pa.checked_add(SPAN)? <= self.ram.size()).then_some(pa | 0x1E3)
    }

    /// The gate of vector `v`: a present 32-bit interrupt gate to the
    /// kernel's handler.
    fn gate(v: u32) -> [u8; 8] {
        let handler = TRAP_VA + if v == 14 { ORD_PAGE_FAULT } else { ORD_GATE };
        let [a, b, c, d] = handler.to_le_bytes();
        [a, b, 0x08, 0, 0, 0x8E, c, d]
    }

    /// The gate of vector `v` as it is in memory, if the title changed it.
    fn title_gate(&self, v: u32) -> Option<[u8; 8]> {
        let mut gate = [0u8; 8];
        let there = self.ram.read(self.idt_pa + 8 * v, &mut gate) && gate[5] & 0x80 != 0;
        (there && gate != Self::gate(v)).then_some(gate)
    }
}

impl TitleTables for KeptTables {
    fn directory_entry(&self, i: u32) -> Option<u32> {
        let now = self.ram.read_u32(DIRECTORY_PA + 4 * i)?;
        let own = self.window_entry(i).is_some_and(|own| (now ^ own) & !USED == 0);
        (now & PRESENT != 0 && !own).then_some(now)
    }

    fn page_fault_handler(&self) -> Option<u32> {
        let gate = self.title_gate(14)?;
        let handler = u32::from_le_bytes([gate[0], gate[1], gate[6], gate[7]]);
        (handler != TRAP_VA + ORD_PAGE_FAULT).then_some(handler)
    }

    fn are_edited(&self) -> bool {
        (0..1024).any(|i| self.directory_entry(i).is_some())
            || (0..256).any(|v| self.title_gate(v).is_some())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::testing::{MapCall, kernel};

    /// What a title wrote to its directory.
    #[derive(Default)]
    struct Written(Mutex<BTreeMap<u32, u32>>, Option<u32>);

    impl TitleTables for Written {
        fn directory_entry(&self, i: u32) -> Option<u32> {
            self.0.lock().unwrap().get(&i).copied()
        }

        fn page_fault_handler(&self) -> Option<u32> {
            self.1
        }

        fn are_edited(&self) -> bool {
            self.1.is_some() || !self.0.lock().unwrap().is_empty()
        }
    }

    const VIEW: u32 = 0x2000_0000;
    const TABLE: u32 = 0x0100_0000;
    const PAGE_1: u32 = 0x0110_0000;
    const PAGE_2: u32 = 0x0120_0000;

    #[test]
    fn a_title_s_page_table_is_followed_as_it_changes() {
        let mut t = kernel();
        let written = Arc::new(Written::default());
        t.k.paging = Paging::new(Some(written.clone()));
        let ram = t.k.gm.ram().clone();
        ram.write(PAGE_1, b"one\0");
        ram.write(PAGE_2, b"two\0");
        ram.write(TABLE + 4, &(PAGE_1 | 3).to_le_bytes());
        let va = VIEW + PAGE_SIZE;

        // Nothing is applied before the title's entry is there.
        t.k.paging_refresh();
        assert!(!t.k.paging_fault(va) && !t.k.gm.mapped(va));
        written.0.lock().unwrap().insert(VIEW / SPAN, TABLE | 3);
        assert!(t.k.paging_fault(va), "a miss looks at the tables");
        assert_eq!(t.k.gm.read_vec(va, 3).unwrap(), b"one");
        assert!(!t.k.paging_fault(va), "it is there: no reason to run again");
        assert!(!t.k.paging_fault(va + PAGE_SIZE), "not present in the table");

        // Another page: no one says so, and the next call sees it. The bits
        // that the processor sets are no change.
        ram.write(TABLE + 4, &(PAGE_2 | 3 | USED).to_le_bytes());
        t.k.paging_refresh();
        assert_eq!(t.k.gm.read_vec(va, 3).unwrap(), b"two");
        t.k.sync_cpu(&mut t.cpu);
        t.cpu.maps.clear();
        ram.write(TABLE + 4, &(PAGE_2 | 3).to_le_bytes());
        t.k.paging_refresh();
        t.k.sync_cpu(&mut t.cpu);
        assert_eq!(t.cpu.maps, []);

        // The entry is cleared: all of it is gone, and the CPU is told.
        written.0.lock().unwrap().clear();
        t.k.paging_refresh();
        assert!(!t.k.gm.mapped(va));
        t.k.sync_cpu(&mut t.cpu);
        assert_eq!(t.cpu.maps, [MapCall::Unmap(va, PAGE_SIZE)]);
    }

    #[test]
    fn a_call_that_misses_a_page_runs_the_title_s_handler_and_returns_to_the_call() {
        let mut t = kernel();
        assert!(!t.k.paging_handler(VIEW, 2), "no handler of its own");
        assert!(!t.k.tables_edited());
        t.k.paging = Paging::new(Some(Arc::new(Written(Mutex::default(), Some(0x0017_67F0)))));
        assert!(t.k.tables_edited());
        t.k.frame.regs.eflags |= eflags::IF;
        let (eip, esp, flags) = (t.k.eip(), t.k.esp(), t.k.frame.regs.eflags);
        assert!(t.k.paging_handler(VIEW, 2));
        assert_eq!((t.k.eip(), t.k.esp()), (0x0017_67F0, esp - 16));
        assert_eq!(t.k.frame.regs.eflags, flags & !eflags::IF);
        let word = |i: u32| t.k.gm.r32(esp - 16 + 4 * i).unwrap();
        assert_eq!([word(0), word(1), word(2), word(3)], [2, eip, 8, flags]);
        assert_eq!(t.k.paging.fault_address, Some(VIEW));
    }

    const IDT: u32 = 0x8002_1000;

    /// A kernel that keeps the tables, as for a backend that has none.
    fn keeping() -> crate::testing::TestKernel {
        let mut t = kernel();
        t.k.paging_keep_tables(IDT);
        t
    }

    fn write_entry(t: &crate::testing::TestKernel, i: u32, entry: u32) {
        assert!(t.k.gm.ram().write(DIRECTORY_PA + 4 * i, &entry.to_le_bytes()));
    }

    #[test]
    fn the_kept_tables_are_as_a_title_expects_them_and_nothing_of_them_is_the_title_s() {
        let t = keeping();
        assert!(!t.k.tables_edited());
        let entry = |i: u32| t.k.gm.ram().read_u32(DIRECTORY_PA + 4 * i).unwrap();
        assert_eq!((entry(0x200), entry(0x20F)), (0x1E3, 0x03C0_01E3), "all 64 MiB");
        assert_eq!((entry(0x210), entry(0x93)), (0, 0), "free, for Hitman 2 and Fable");

        // A state from before they were kept has zeros there.
        assert!(t.k.gm.ram().fill(DIRECTORY_PA, 0, PAGE_SIZE as usize));
        assert!(t.k.gm.ram().fill(IDT & !CONTIG_WINDOW, 0, 256 * 8));
        assert!(!t.k.tables_edited());
        assert_eq!(t.k.paging.edited.as_ref().unwrap().page_fault_handler(), None);
    }

    #[test]
    fn a_title_s_own_access_is_given_what_its_tables_have() {
        let mut t = keeping();
        assert!(!t.k.paging_guest_fault(VIEW, 0), "nothing has it");
        // Fable's: a table of its own, and the directory as a table, which
        // shows the tables at 0x24000000.
        const SELF: u32 = 0x2400_0000;
        t.k.gm.ram().write(PAGE_1, b"one\0");
        t.k.gm.ram().write(TABLE, &(PAGE_1 | 3).to_le_bytes());
        write_entry(&t, VIEW / SPAN, TABLE | 3);
        write_entry(&t, SELF / SPAN, DIRECTORY_PA | 3);
        assert!(t.k.paging_guest_fault(VIEW, 0));
        assert_eq!(t.k.gm.read_vec(VIEW, 3).unwrap(), b"one");
        let shown = SELF + VIEW / SPAN * PAGE_SIZE;
        assert_eq!(t.k.gm.r32(shown).unwrap(), PAGE_1 | 3, "its table");
        let directory = SELF + SELF / SPAN * PAGE_SIZE;
        assert_eq!(t.k.gm.r32(directory + VIEW / SPAN * 4).unwrap(), TABLE | 3);

        // It changes an entry and flushes the TLB.
        t.k.gm.ram().write(TABLE, &0u32.to_le_bytes());
        t.entry(xb_cpu::Exit::TlbFlush);
        assert!(!t.k.gm.mapped(VIEW));

        // The console's self-map window is mapped as MMIO and synthesizes live
        // PDEs (4 MiB RAM view at 0x8000_0000, supervisor self-map at 0x300)
        // and PTEs from the current address space.
        assert!(t.k.gm.space.entry(0xC030_0D00).is_mmio());
        let ram_size = t.k.gm.ram_size();
        let ram_page = |p: u32| {
            let e = t.k.gm.space.entry(p << 12);
            e.is_ram().then(|| (e.pa(), e.access() == Access::ReadWrite))
        };
        assert_eq!(selfmap_read(ram_size, 0x30_0000 + 0x200 * 4, 4, ram_page), 0x0000_01E3);
        assert_eq!(selfmap_read(ram_size, 0x30_0000 + 0x300 * 4, 4, ram_page), 0x0000_0063);
        assert_eq!(selfmap_read(ram_size, 0x30_0D00, 4, ram_page), 0x0000_0067);
        assert_eq!(selfmap_read(ram_size, 0x30_0400, 4, ram_page), 0);
        // A mapped user page shows up in both its PDE and its PTE (and clears RW when read-only).
        let user_va = 0x0040_1000u32;
        assert!(t.k.gm.alloc_at(user_va, PAGE_SIZE));
        let user_pa = t.k.gm.phys_of(user_va).unwrap();
        let ram_page = |p: u32| {
            let e = t.k.gm.space.entry(p << 12);
            e.is_ram().then(|| (e.pa(), e.access() == Access::ReadWrite))
        };
        assert_eq!(selfmap_read(ram_size, 0x30_0000 + (user_va >> 22) * 4, 4, ram_page), 0x067);
        assert_eq!(selfmap_read(ram_size, (user_va >> 12) * 4, 4, ram_page), user_pa | 0x067);
        t.k.gm.protect(user_va, PAGE_SIZE, Access::Read);
        let ram_page = |p: u32| {
            let e = t.k.gm.space.entry(p << 12);
            e.is_ram().then(|| (e.pa(), e.access() == Access::ReadWrite))
        };
        assert_eq!(selfmap_read(ram_size, (user_va >> 12) * 4, 4, ram_page), user_pa | 0x065);
        // Yielding to a title-owned PDE at 0xC000_0000 unmaps the MMIO window,
        // and clearing it restores the MMIO window.
        write_entry(&t, SELFMAP_VA / SPAN, TABLE | 3);
        t.k.paging_sync();
        assert!(!t.k.gm.space.entry(SELFMAP_VA).is_mmio());
        write_entry(&t, SELFMAP_VA / SPAN, 0);
        t.k.paging_sync();
        assert!(t.k.gm.space.entry(SELFMAP_VA).is_mmio());
    }

    #[test]
    fn a_fault_the_title_s_handler_passes_on_is_raised_where_it_was() {
        let mut t = keeping();
        const HANDLER: u32 = 0x0017_67F0;
        let [a, b, c, d] = HANDLER.to_le_bytes();
        let ram = t.k.gm.ram().clone();
        let gate = (IDT & !CONTIG_WINDOW) + 14 * 8;
        let mut old = [0u8; 8];
        assert!(ram.read(gate, &mut old));
        assert!(ram.write(gate, &[a, b]) && ram.write(gate + 6, &[c, d]));
        assert!(t.k.tables_edited());

        let (eip, esp, flags) = (t.k.eip(), t.k.esp(), t.k.frame.regs.eflags);
        t.entry(xb_cpu::Exit::Exception { vector: 14, error_code: 2, address: VIEW });
        assert_eq!((t.k.eip(), t.k.esp()), (HANDLER, esp - 16));
        // Not one of its pages: it jumps to the handler that was there, with
        // the stack as it found it.
        let passed_on = u32::from_le_bytes([old[0], old[1], old[6], old[7]]);
        assert_eq!(passed_on, TRAP_VA + ORD_PAGE_FAULT);
        t.k.set_eip(passed_on);
        // The title has no exception handler for it, which the reason says
        // with where the access was, and not where its fault handler is.
        t.k.paging_passed_on();
        assert_eq!((t.k.eip(), t.k.esp()), (eip, esp));
        assert_eq!(t.k.frame.regs.eflags & eflags::IF, flags & eflags::IF);
        let why = t.stop_reason().expect("stopped");
        for part in [format!("write of {VIEW:08x}"), format!("{eip:08x}")] {
            assert!(why.contains(&part), "{part} in {why}");
        }
    }

    #[test]
    fn where_the_processor_has_the_tables_its_faults_are_not_taken_again() {
        let mut t = kernel();
        let written = Written(Mutex::new([(VIEW / SPAN, TABLE | 3)].into()), Some(0x0017_67F0));
        t.k.paging = Paging::new(Some(Arc::new(written)));
        t.k.gm.ram().write(TABLE, &(PAGE_1 | 3).to_le_bytes());
        // Its handler has had this one, and went on to the backend's.
        assert!(!t.k.paging_guest_fault(VIEW, 0));
    }

    #[test]
    fn a_4_mib_entry_is_another_view_and_the_directory_itself_is_left_out() {
        let mut t = kernel();
        let written = Arc::new(Written::default());
        t.k.paging = Paging::new(Some(written.clone()));
        t.k.gm.ram().write(PAGE_1, b"one\0");
        // As Hitman 2's, and as Fable's window on its tables.
        written.0.lock().unwrap().insert(0x8800_0000 / SPAN + 4, 0x0100_0000 | 0x1E3);
        written.0.lock().unwrap().insert(VIEW / SPAN, DIRECTORY_PA | 3);
        assert!(t.k.paging_fault(0x8800_0000 + PAGE_1));
        assert_eq!(t.k.gm.read_vec(0x8800_0000 + PAGE_1, 3).unwrap(), b"one");
        assert!(!t.k.paging_fault(VIEW));
        // A page is still at the address the kernel gave it.
        assert_eq!(t.k.gm.space.va_of(PAGE_1), None);
    }
}

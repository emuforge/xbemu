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
//! it puts in the IDT. The processor runs it for the title's own accesses.
//! For a kernel call's (it reads files into such memory) the kernel does what
//! the processor would, and the handler returns to the call.

use std::collections::BTreeMap;
use std::sync::Arc;

use xb_cpu::{Access, TitleTables, eflags};
use xb_types::PAGE_SIZE;

use crate::kernel::Kernel;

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
    /// CR2 for the title's page fault handler, which runs next.
    pub(crate) fault_address: Option<u32>,
    /// The title's directory entries, by index, and the table of one that
    /// names one.
    entries: BTreeMap<u32, (u32, Option<Table>)>,
}

impl Paging {
    pub(crate) fn new(edited: Option<Arc<dyn TitleTables>>) -> Self {
        Self { edited, fault_address: None, entries: BTreeMap::new() }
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

    /// A kernel call touched `va`, which nothing maps: the title's page fault
    /// handler runs, as for an access of the title's, if it has one. It
    /// returns to the call, which runs again.
    pub(crate) fn paging_handler(&mut self, va: u32, write: bool) -> bool {
        let handler = self.paging.edited.as_ref().and_then(|t| t.page_fault_handler());
        let Some(handler) = handler else { return false };
        // As an interrupt gate in ring 0: EFLAGS, CS, EIP and the error code
        // (bit 1: a store). Nothing is there, so bit 0 is clear.
        let esp = self.esp().wrapping_sub(16);
        let frame = [u32::from(write) << 1, self.eip(), 0x08, self.frame.regs.eflags];
        let bytes: Vec<u8> = frame.iter().flat_map(|w| w.to_le_bytes()).collect();
        if self.gm.write(esp, &bytes).is_err() {
            return false;
        }
        self.set_esp(esp);
        self.set_eip(handler);
        self.frame.regs.eflags &= !eflags::IF;
        self.paging.fault_address = Some(va);
        true
    }

    /// Applies what the title changed in its directory and tables.
    fn paging_sync(&mut self) {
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
    }

    /// Directory entry `i` is the title's `entry` now.
    fn paging_add(&mut self, i: u32, entry: u32) {
        let pa = entry & !(PAGE_SIZE - 1);
        let mut table = None;
        if entry & LARGE != 0 {
            // A view of RAM like the windows: it holds no page in place.
            self.gm.map_title(i * SPAN, entry & !(SPAN - 1), SPAN, access_of(entry), false);
        } else if pa != DIRECTORY_PA {
            table = Some(Box::new([0; 1024]));
        } // else the directory named itself: a view of the tables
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

/// Where the directory is in RAM (the backend's, which CR3 names).
pub(crate) const DIRECTORY_PA: u32 = 0xF000;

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
        assert!(!t.k.paging_handler(VIEW, true), "no handler of its own");
        assert!(!t.k.tables_edited());
        t.k.paging = Paging::new(Some(Arc::new(Written(Mutex::default(), Some(0x0017_67F0)))));
        assert!(t.k.tables_edited());
        t.k.frame.regs.eflags |= eflags::IF;
        let (eip, esp, flags) = (t.k.eip(), t.k.esp(), t.k.frame.regs.eflags);
        assert!(t.k.paging_handler(VIEW, true));
        assert_eq!((t.k.eip(), t.k.esp()), (0x0017_67F0, esp - 16));
        assert_eq!(t.k.frame.regs.eflags, flags & !eflags::IF);
        let word = |i: u32| t.k.gm.r32(esp - 16 + 4 * i).unwrap();
        assert_eq!([word(0), word(1), word(2), word(3)], [2, eip, 8, flags]);
        assert_eq!(t.k.paging.fault_address, Some(VIEW));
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

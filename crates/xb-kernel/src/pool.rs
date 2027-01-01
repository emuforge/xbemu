//! The kernel pool.
//!
//! Guest memory for ExAllocatePool and kernel objects: an initial range in
//! physical RAM reached through the contiguous window, then 64 KiB chunks
//! added as it fills. First-fit over a sorted free list kept on the host;
//! blocks are 16-byte aligned.
//!
//! The chunks are pages mapped at addresses of their own ([`POOL_VA`]), as
//! the console's pool is: system memory, under its own addresses, never in
//! the way of a contiguous block. Here their pages move out of a contiguous
//! block's way as the title's virtual pages do. RalliSport Challenge 2 frees
//! a race's blocks and asks for 25.3 MiB as its main menu comes back, with
//! 48 MiB free. Four pages of chunks, with objects still in them, stood in
//! every window it could have when they were in the contiguous window, and
//! the title showed its dirty disc screen.

use xb_types::{CONTIG_WINDOW, PAGE_SIZE, align_up};

use crate::kernel::{GPU_WINDOW, Kernel};

const POOL_ALIGN: u32 = 16;
const POOL_CHUNK: u32 = 0x10000;
const POOL_RANGES: usize = 8192;

/// Where the pool's chunks are mapped, up to the GPU's view of RAM: room
/// for all of a debug kit's 128 MiB. The kernel's stacks are below. A
/// savestate from before has its chunks in the contiguous window, and they
/// stay there.
pub(crate) const POOL_VA: u32 = 0xE800_0000;
const _: () = assert!(GPU_WINDOW - POOL_VA >= 128 << 20);

/// The pool's bookkeeping.
#[derive(Default)]
pub(crate) struct Pool {
    /// The initial range: it stays (`give_back`).
    first: (u32, u32),
    /// Bytes the pool spans.
    pub len: u32,
    /// Free ranges `(va, len)`, sorted by address.
    pub free: Vec<(u32, u32)>,
    /// Live ExAllocatePool bytes, object bytes, bytes a full free list dropped.
    pub ex: u32,
    pub ob: u32,
    pub lost: u32,
    given_logged: u32,
    out_logged: u32,
}

impl Pool {
    /// The range the pool began with, which it keeps: `(va, len)`.
    pub(crate) const fn first(&self) -> (u32, u32) {
        self.first
    }

    /// Bytes on the free list.
    pub(crate) fn free_bytes(&self) -> u32 {
        self.free.iter().map(|r| r.1).sum()
    }
}

impl Kernel {
    pub(crate) fn pool_init(&mut self, va: u32, len: u32) {
        self.pool.first = (va, len);
        self.pool.len = len;
        self.pool.free = vec![(va, len)];
        self.gm.kfill(va, 0, len);
    }

    /// More pool: a chunk of free pages, mapped where no page of the pool
    /// is, joins the free list. If a 64 KiB chunk does not fit, falls back
    /// to page granularity and reclaims spare pages via [`Kernel::mm_make_room`].
    fn pool_grow(&mut self, size: u32) -> bool {
        let mut chunk = align_up(size.max(POOL_CHUNK), POOL_CHUNK);
        let mut va = self.gm.space.find_free(chunk, POOL_VA, GPU_WINDOW, POOL_CHUNK, false);
        if va.is_none_or(|v| !self.gm.alloc_at(v, chunk)) {
            chunk = align_up(size, PAGE_SIZE);
            va = if self.mm_make_room(chunk) {
                self.gm.space.find_free(chunk, POOL_VA, GPU_WINDOW, PAGE_SIZE, false)
            } else {
                None
            };
            if va.is_none_or(|v| !self.gm.alloc_at(v, chunk)) {
                return false;
            }
        }
        let va = va.expect("allocated pool chunk");
        self.pool.len += chunk;
        self.pool_free(va, chunk);
        true
    }

    /// Allocates `size` zeroed bytes; 0 when RAM is out.
    pub(crate) fn pool_alloc(&mut self, size: u32) -> u32 {
        let size = align_up(size.max(1), POOL_ALIGN);
        loop {
            if let Some(i) = self.pool.free.iter().position(|r| r.1 >= size) {
                let r = &mut self.pool.free[i];
                let va = r.0;
                r.0 += size;
                r.1 -= size;
                if r.1 == 0 {
                    self.pool.free.remove(i);
                }
                self.gm.kfill(va, 0, size);
                return va;
            }
            if !self.pool_grow(size) {
                self.pool.out_logged += 1;
                let n = self.pool.out_logged;
                if n <= 4 || n.is_power_of_two() {
                    log::error!(target: "kernel", "pool: out of kernel pool for {size} bytes (#{n}; RAM free {} KiB:{})",
                        self.gm.phys.free_bytes() >> 10, self.gm.phys.free_runs_text());
                    self.log_out_of_memory("out of kernel pool");
                }
                return 0;
            }
        }
    }

    /// Gives `size` bytes at `va` back.
    pub(crate) fn pool_free(&mut self, va: u32, size: u32) {
        let size = align_up(size.max(1), POOL_ALIGN);
        let f = &mut self.pool.free;
        let i = f.partition_point(|r| r.0 < va);
        let join_prev = i > 0 && f[i - 1].0 + f[i - 1].1 == va;
        let join_next = i < f.len() && va + size == f[i].0;
        if join_prev && join_next {
            f[i - 1].1 += size + f[i].1;
            f.remove(i);
        } else if join_prev {
            f[i - 1].1 += size;
        } else if join_next {
            f[i].0 = va;
            f[i].1 += size;
        } else if f.len() < POOL_RANGES {
            f.insert(i, (va, size));
        } else {
            self.pool.lost += size;
        }
    }

    /// The pages the free list holds whole, outside the initial range: the
    /// bytes [`Kernel::pool_give_back`] would return to RAM.
    pub(crate) fn pool_spare_bytes(&self) -> u32 {
        let (first_va, first_len) = self.pool.first;
        let first_end = first_va + first_len;
        let mut n = 0u32;
        for &(va, len) in &self.pool.free {
            let end = va + len;
            let mut a = align_up(va, PAGE_SIZE);
            let mut b = end & !(PAGE_SIZE - 1);
            if a < first_end && b > first_va {
                if a >= first_va {
                    a = first_end;
                } else {
                    b = first_va;
                }
            }
            if a < b {
                n = n.saturating_add(b - a);
            }
        }
        n
    }

    /// The pages the free list holds whole, outside the initial range (the
    /// objects made at boot are there), back to RAM; the bytes given back.
    /// The chunks the pool grew by are never freed otherwise: a contiguous
    /// allocation that finds no window calls this.
    pub(crate) fn pool_give_back(&mut self) -> u32 {
        let mut given = 0;
        let (first_va, first_len) = self.pool.first;
        let first_end = first_va + first_len;
        let mut i = 0;
        while i < self.pool.free.len() {
            let (va, len) = self.pool.free[i];
            let end = va + len;
            let mut a = align_up(va, PAGE_SIZE);
            let mut b = end & !(PAGE_SIZE - 1);
            if a < first_end && b > first_va {
                if a >= first_va {
                    a = first_end;
                } else {
                    b = first_va;
                }
            }
            if a >= b {
                i += 1;
                continue;
            }
            let (head, tail) = (a > va, b < end);
            if head && tail {
                if self.pool.free.len() == POOL_RANGES {
                    i += 1;
                    continue;
                }
                self.pool.free[i].1 = a - va;
                self.pool.free.insert(i + 1, (b, end - b));
                i += 2;
            } else if head {
                self.pool.free[i].1 = a - va;
                i += 1;
            } else if tail {
                self.pool.free[i] = (b, end - b);
                i += 1;
            } else {
                self.pool.free.remove(i);
            }
            if a >= POOL_VA {
                self.gm.free_at(a, b - a);
            } else {
                self.gm.free_phys(a - CONTIG_WINDOW, b - a); // a chunk of an older state
            }
            given += b - a;
        }
        if given != 0 {
            if self.pool.len >= first_len + given {
                self.pool.len -= given;
            }
            self.pool.given_logged += 1;
            let n = self.pool.given_logged;
            if n <= 4 || n.is_power_of_two() {
                log::debug!(target: "kernel", "pool: {} KiB with nothing in them back to RAM (#{n})", given >> 10);
            }
        }
        given
    }
}

xb_types::state_fields!(Pool { first, len, free, ex, ob, lost });

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::kernel;

    #[test]
    fn the_pool_grows_by_pages_of_its_own_that_kernel_access_reaches_across() {
        let mut t = kernel();
        let mut blocks = Vec::new();
        let grown = loop {
            let va = t.k.pool_alloc(0x0FF0);
            assert_ne!(va, 0);
            blocks.push(va);
            if va >= POOL_VA {
                break va;
            }
        };
        assert!(t.k.gm.mapped(grown) && grown < GPU_WINDOW);
        // Kernel access over two of its pages, which need not be consecutive
        // in RAM: here the second one is moved away.
        let boundary = (grown & !(POOL_CHUNK - 1)) + PAGE_SIZE;
        let pa = t.k.gm.phys_of(boundary).unwrap();
        assert_ne!(t.call32("MmAllocateContiguousMemoryEx", &[PAGE_SIZE, pa, pa, 0, 4]), 0);
        assert_ne!(t.k.gm.phys_of(boundary - 1).unwrap() + 1, t.k.gm.phys_of(boundary).unwrap());
        t.k.gm.kwrite(boundary - 3, b"across");
        assert_eq!(t.k.gm.read_vec(boundary - 3, 6).unwrap(), b"across");
        t.k.gm.kfill(boundary - 1, 0x5A, 2);
        assert_eq!(t.k.gm.read_vec(boundary - 3, 6).unwrap(), b"acZZss");
        t.k.gm.kw32(boundary - 2, 0xA1B2_C3D4);
        assert_eq!(t.k.gm.kr32(boundary - 2), 0xA1B2_C3D4);
        assert_eq!(t.k.gm.r32(boundary - 2), Ok(0xA1B2_C3D4));
        t.k.gm.kw16(boundary - 1, 0x7788);
        assert_eq!(t.k.gm.r16(boundary - 1), Ok(0x7788));

        // Freed whole, its pages go back to RAM, and come back as it grows.
        let free = t.k.gm.phys.free_pages();
        for &va in blocks.iter().filter(|&&va| va >= POOL_VA) {
            t.k.pool_free(va, 0x0FF0);
        }
        assert!(t.k.pool_give_back() >= POOL_CHUNK);
        assert!(t.k.gm.phys.free_pages() >= free + POOL_CHUNK / PAGE_SIZE);
        assert!(!t.k.gm.mapped(grown));
        while t.k.pool_alloc(0x0FF0) < POOL_VA {}
        assert!(t.k.gm.mapped(grown));
    }

    /// RalliSport Challenge 2's: pages of the pool with objects in them
    /// stood in every window of the block it asked for.
    #[test]
    fn a_contiguous_block_moves_the_pool_s_pages_out_of_its_way() {
        let mut t = kernel();
        let object = loop {
            let va = t.k.pool_alloc(0x100);
            if va >= POOL_VA {
                break va;
            }
        };
        t.k.gm.kw32(object, 0x0B1E_C700);
        let pa = t.k.gm.phys_of(object).unwrap() & !(PAGE_SIZE - 1);
        // The one window is that page.
        let block = t.call32("MmAllocateContiguousMemoryEx", &[PAGE_SIZE, pa, pa, 0, 4]);
        assert_eq!(block, CONTIG_WINDOW | pa);
        assert_ne!(t.k.gm.phys_of(object).unwrap() & !(PAGE_SIZE - 1), pa);
        assert_eq!(t.k.gm.kr32(object), 0x0B1E_C700);
    }
}

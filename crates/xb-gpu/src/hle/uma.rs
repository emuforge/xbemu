//! Unified memory resource table and host zero-copy RAM capability query.
//!
//! Tracks guest physical memory ranges belonging to GPU surfaces and textures
//! with generational invalidation when overlapping memory is written or
//! reclaimed, and exposes the platform zero-copy guest-RAM query.

use super::hash::FastHashMap;
use super::mem::ranges_overlap;

/// An entry in [`UmaTable`] associating a resource object ID with a guest
/// physical memory range and its invalidation generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UmaEntry {
    /// Front-end resource or surface object ID.
    pub id: u32,
    /// Start guest physical address of the range.
    pub pa: u32,
    /// Byte length of the range.
    pub len: u32,
    /// Generation at which this entry was last registered or refreshed.
    pub generation: u64,
    /// Generation at which an overlapping invalidation last touched this entry
    /// (`0` if never invalidated since registration).
    pub invalidated_gen: u64,
}

impl UmaEntry {
    /// Returns `true` if no overlapping range invalidation has occurred since
    /// this entry was registered or refreshed.
    #[inline]
    #[must_use]
    pub const fn is_fresh(&self) -> bool {
        self.invalidated_gen < self.generation
    }
}

/// Unified memory table tracking guest-RAM spans for GPU surfaces and
/// resources with overlap queries and generational invalidation.
#[derive(Clone, Debug, Default)]
pub struct UmaTable {
    entries: FastHashMap<u32, UmaEntry>,
    generation: u64,
}

impl UmaTable {
    /// Creates an empty unified memory table.
    #[must_use]
    pub fn new() -> Self {
        Self { entries: FastHashMap::default(), generation: 0 }
    }

    /// Current monotonic generation counter.
    #[inline]
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Number of tracked resources.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no resources are tracked.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Removes all entries and advances the generation counter.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.generation += 1;
    }

    /// Inserts or updates resource `id` covering `[pa, pa + len)` and returns
    /// its new generation.
    pub fn insert(&mut self, id: u32, pa: u32, len: u32) -> u64 {
        self.generation += 1;
        let g = self.generation;
        self.entries.insert(id, UmaEntry { id, pa, len, generation: g, invalidated_gen: 0 });
        g
    }

    /// Removes resource `id` if present.
    pub fn remove(&mut self, id: u32) -> Option<UmaEntry> {
        self.entries.remove(&id)
    }

    /// Looks up resource `id`.
    #[must_use]
    pub fn get(&self, id: u32) -> Option<&UmaEntry> {
        self.entries.get(&id)
    }

    /// Iterates over every tracked entry whose span overlaps `[pa, pa + len)`.
    pub fn overlapping(&self, pa: u32, len: u32) -> impl Iterator<Item = &UmaEntry> {
        let len64 = u64::from(len);
        self.entries.values().filter(move |e| ranges_overlap(e.pa, u64::from(e.len), pa, len64))
    }

    /// Marks every tracked entry overlapping `[pa, pa + len)` as invalidated at
    /// a new generation, returning how many entries were affected.
    pub fn invalidate_range(&mut self, pa: u32, len: u32) -> usize {
        if len == 0 {
            return 0;
        }
        self.generation += 1;
        let g = self.generation;
        let len64 = u64::from(len);
        let mut count = 0usize;
        for entry in self.entries.values_mut() {
            if ranges_overlap(entry.pa, u64::from(entry.len), pa, len64) {
                entry.invalidated_gen = g;
                count += 1;
            }
        }
        count
    }

    /// Marks every tracked entry overlapping `[pa, pa + len)` except `except_id`
    /// as invalidated at a new generation, returning how many entries were
    /// affected.
    pub fn invalidate_range_except(&mut self, pa: u32, len: u32, except_id: u32) -> usize {
        if len == 0 {
            return 0;
        }
        self.generation += 1;
        let g = self.generation;
        let len64 = u64::from(len);
        let mut count = 0usize;
        for entry in self.entries.values_mut() {
            if entry.id != except_id && ranges_overlap(entry.pa, u64::from(entry.len), pa, len64) {
                entry.invalidated_gen = g;
                count += 1;
            }
        }
        count
    }

    /// Returns `true` if `id` is still present, matches `expected_gen`, and has
    /// not been invalidated since that generation.
    #[must_use]
    pub fn is_valid(&self, id: u32, expected_gen: u64) -> bool {
        self.entries
            .get(&id)
            .is_some_and(|e| e.generation == expected_gen && e.invalidated_gen < expected_gen)
    }
}

/// Allocates a platform zero-copy guest-RAM file descriptor when supported.
///
/// Desktop targets allocate guest RAM through `xb-mem` and import via host
/// pointer when available, so this always returns `None` outside Android.
#[must_use]
pub const fn uma_ram_fd(_size: usize) -> Option<i32> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uma_table_detects_overlaps_and_invalidates_by_generation() {
        let mut t = UmaTable::new();
        let g1 = t.insert(1, 0x1000, 0x2000); // [0x1000, 0x3000)
        let g2 = t.insert(2, 0x3000, 0x1000); // [0x3000, 0x4000) adjacent, no overlap
        let g3 = t.insert(3, 0x2800, 0x1000); // [0x2800, 0x3800) overlaps both

        assert_eq!(t.len(), 3);
        assert!(t.is_valid(1, g1));
        assert!(t.is_valid(2, g2));
        assert!(t.is_valid(3, g3));

        let mut ids: Vec<u32> = t.overlapping(0x2F00, 0x200).map(|e| e.id).collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 2, 3]);

        // Invalidate only [0x1000, 0x2800): hits entry 1 only.
        assert_eq!(t.invalidate_range(0x1000, 0x1800), 1);
        assert!(!t.is_valid(1, g1));
        assert!(!t.get(1).expect("entry 1").is_fresh());
        assert!(t.is_valid(2, g2));
        assert!(t.is_valid(3, g3));

        // Re-inserting entry 1 refreshes its generation and validity.
        let g1_new = t.insert(1, 0x1000, 0x2000);
        assert!(g1_new > g1);
        assert!(t.is_valid(1, g1_new));
        assert!(!t.is_valid(1, g1));

        // Invalidate except entry 3 across [0x2800, 0x3800): hits 1 and 2, spares 3.
        assert_eq!(t.invalidate_range_except(0x2800, 0x1000, 3), 2);
        assert!(!t.is_valid(1, g1_new));
        assert!(!t.is_valid(2, g2));
        assert!(t.is_valid(3, g3));
    }
}

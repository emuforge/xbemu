//! Pure-Rust XXH64 hash and fast non-cryptographic map hasher for GPU caches.
//!
//! Implements the 64-bit xxHash (`XXH64`) specification in safe Rust with both
//! one-shot ([`xxh64`]) and streaming ([`Xxh64`]) interfaces, plus a fast
//! multiplicative hasher ([`FastHasher`]) for internal Vulkan object maps.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

const PRIME64_1: u64 = 0x9E37_79B1_85EB_CA87;
const PRIME64_2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const PRIME64_3: u64 = 0x1656_67B1_9E37_79F9;
const PRIME64_4: u64 = 0x85EB_CA77_C2B2_AE63;
const PRIME64_5: u64 = 0x27D4_EB2F_1656_67C5;

#[inline]
fn round(acc: u64, input: u64) -> u64 {
    acc.wrapping_add(input.wrapping_mul(PRIME64_2)).rotate_left(31).wrapping_mul(PRIME64_1)
}

#[inline]
fn merge_round(acc: u64, val: u64) -> u64 {
    let val = round(0, val);
    (acc ^ val).wrapping_mul(PRIME64_1).wrapping_add(PRIME64_4)
}

#[inline]
fn avalanche(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(PRIME64_2);
    h ^= h >> 29;
    h = h.wrapping_mul(PRIME64_3);
    h ^= h >> 32;
    h
}

#[inline]
fn read_u64_le(bytes: &[u8]) -> u64 {
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

#[inline]
fn read_u32_le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

#[inline]
fn finalize_tail(mut h: u64, mut rest: &[u8]) -> u64 {
    while rest.len() >= 8 {
        let k1 = round(0, read_u64_le(rest));
        h ^= k1;
        h = h.rotate_left(27).wrapping_mul(PRIME64_1).wrapping_add(PRIME64_4);
        rest = &rest[8..];
    }
    if rest.len() >= 4 {
        let k1 = u64::from(read_u32_le(rest)).wrapping_mul(PRIME64_1);
        h ^= k1;
        h = h.rotate_left(23).wrapping_mul(PRIME64_2).wrapping_add(PRIME64_3);
        rest = &rest[4..];
    }
    for &b in rest {
        h ^= u64::from(b).wrapping_mul(PRIME64_5);
        h = h.rotate_left(11).wrapping_mul(PRIME64_1);
    }
    avalanche(h)
}

/// Fast non-cryptographic multiplicative hasher (`FxHash` style) for internal
/// GPU lookup tables (pipelines, surfaces, textures, samplers).
#[derive(Clone, Copy, Debug, Default)]
pub struct FastHasher(u64);

const FX_K: u64 = 0x517C_C1B7_2722_0A95;

impl FastHasher {
    #[inline]
    fn add_word(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(FX_K);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            self.add_word(read_u64_le(bytes));
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            self.add_word(u64::from(read_u32_le(bytes)));
            bytes = &bytes[4..];
        }
        for &b in bytes {
            self.add_word(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_word(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_word(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_word(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_word(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_word(i as u64);
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.add_word(u64::from(i as u32));
    }
}

/// [`std::hash::BuildHasher`] producing [`FastHasher`] instances.
pub type FastBuildHasher = BuildHasherDefault<FastHasher>;

/// [`HashMap`] using [`FastHasher`] for low-overhead internal GPU lookups.
pub type FastHashMap<K, V> = HashMap<K, V, FastBuildHasher>;

/// [`HashSet`] using [`FastHasher`] for low-overhead internal GPU lookups.
pub type FastHashSet<K> = HashSet<K, FastBuildHasher>;

/// Computes the 64-bit `XXH64` digest of `data` with the given `seed`.
#[must_use]
pub fn xxh64(data: &[u8], seed: u64) -> u64 {
    let len = data.len() as u64;
    let mut rest = data;
    let mut h = if rest.len() >= 32 {
        let mut v1 = seed.wrapping_add(PRIME64_1).wrapping_add(PRIME64_2);
        let mut v2 = seed.wrapping_add(PRIME64_2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(PRIME64_1);

        while rest.len() >= 32 {
            v1 = round(v1, read_u64_le(&rest[0..8]));
            v2 = round(v2, read_u64_le(&rest[8..16]));
            v3 = round(v3, read_u64_le(&rest[16..24]));
            v4 = round(v4, read_u64_le(&rest[24..32]));
            rest = &rest[32..];
        }

        let mut acc = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        acc = merge_round(acc, v1);
        acc = merge_round(acc, v2);
        acc = merge_round(acc, v3);
        acc = merge_round(acc, v4);
        acc
    } else {
        seed.wrapping_add(PRIME64_5)
    };

    h = h.wrapping_add(len);
    finalize_tail(h, rest)
}

/// Computes the 64-bit `XXH64` digest of `data` with seed `0`.
#[inline]
#[must_use]
pub fn xxh64_default(data: &[u8]) -> u64 {
    xxh64(data, 0)
}

/// Streaming `XXH64` hasher.
///
/// Produces identical output to [`xxh64`] regardless of how the input is split
/// across [`Xxh64::update`] calls.
#[derive(Clone, Debug)]
pub struct Xxh64 {
    seed: u64,
    total_len: u64,
    v1: u64,
    v2: u64,
    v3: u64,
    v4: u64,
    buf: [u8; 32],
    buf_len: usize,
}

impl Xxh64 {
    /// Creates a new streaming `XXH64` hasher initialized with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            seed,
            total_len: 0,
            v1: seed.wrapping_add(PRIME64_1).wrapping_add(PRIME64_2),
            v2: seed.wrapping_add(PRIME64_2),
            v3: seed,
            v4: seed.wrapping_sub(PRIME64_1),
            buf: [0; 32],
            buf_len: 0,
        }
    }

    /// Feeds `data` into the hasher.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);

        if self.buf_len + data.len() < 32 {
            self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
            self.buf_len += data.len();
            return;
        }

        if self.buf_len > 0 {
            let need = 32 - self.buf_len;
            self.buf[self.buf_len..32].copy_from_slice(&data[..need]);
            self.v1 = round(self.v1, read_u64_le(&self.buf[0..8]));
            self.v2 = round(self.v2, read_u64_le(&self.buf[8..16]));
            self.v3 = round(self.v3, read_u64_le(&self.buf[16..24]));
            self.v4 = round(self.v4, read_u64_le(&self.buf[24..32]));
            self.buf_len = 0;
            data = &data[need..];
        }

        while data.len() >= 32 {
            self.v1 = round(self.v1, read_u64_le(&data[0..8]));
            self.v2 = round(self.v2, read_u64_le(&data[8..16]));
            self.v3 = round(self.v3, read_u64_le(&data[16..24]));
            self.v4 = round(self.v4, read_u64_le(&data[24..32]));
            data = &data[32..];
        }

        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    /// Finalizes and returns the 64-bit digest without resetting the hasher.
    #[must_use]
    pub fn finish(&self) -> u64 {
        let mut h = if self.total_len >= 32 {
            let mut acc = self
                .v1
                .rotate_left(1)
                .wrapping_add(self.v2.rotate_left(7))
                .wrapping_add(self.v3.rotate_left(12))
                .wrapping_add(self.v4.rotate_left(18));
            acc = merge_round(acc, self.v1);
            acc = merge_round(acc, self.v2);
            acc = merge_round(acc, self.v3);
            acc = merge_round(acc, self.v4);
            acc
        } else {
            self.seed.wrapping_add(PRIME64_5)
        };
        h = h.wrapping_add(self.total_len);
        finalize_tail(h, &self.buf[..self.buf_len])
    }
}

impl Default for Xxh64 {
    fn default() -> Self {
        Self::new(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sanity_buffer(len: usize) -> Vec<u8> {
        const PRIME32: u64 = 2_654_435_761;
        const PRIME64: u64 = 11_400_714_785_074_694_797;
        let mut byte_gen = PRIME32;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push((byte_gen >> 56) as u8);
            byte_gen = byte_gen.wrapping_mul(PRIME64);
        }
        out
    }

    #[test]
    fn xxh64_matches_official_specification_vectors() {
        const SEED: u64 = 2_654_435_761;
        let buf = sanity_buffer(222);

        // Official xxHash XXH64 reference vectors (xxhash specification).
        assert_eq!(xxh64(&[], 0), 0xEF46_DB37_51D8_E999);
        assert_eq!(xxh64(&[], SEED), 0xAC75_FDA2_929B_17EF);
        assert_eq!(xxh64(&buf[..1], 0), 0xE934_A84A_DB05_2768);
        assert_eq!(xxh64(&buf[..1], SEED), 0x5014_6076_43A9_B4C3);
        assert_eq!(xxh64(&buf[..4], 0), 0x9136_A0DC_A574_57EE);
        assert_eq!(xxh64(&buf[..14], 0), 0x8282_DCC4_994E_35C8);
        assert_eq!(xxh64(&buf[..14], SEED), 0xC3BD_6BF6_3DEB_6DF0);
        assert_eq!(xxh64(&buf[..222], 0), 0xB641_AE8C_B691_C174);
        assert_eq!(xxh64(&buf[..222], SEED), 0x20CB_8AB7_AE10_C14A);
    }

    #[test]
    fn streaming_xxh64_agrees_with_one_shot_across_all_chunk_sizes() {
        let data = sanity_buffer(257);
        for &seed in &[0u64, 0x1234_5678_9ABC_DEF0] {
            for &len in &[0usize, 1, 3, 4, 7, 8, 15, 16, 31, 32, 33, 63, 64, 100, 257] {
                let expected = xxh64(&data[..len], seed);
                for &chunk in &[1usize, 3, 7, 13, 32, 40] {
                    let mut h = Xxh64::new(seed);
                    for part in data[..len].chunks(chunk) {
                        h.update(part);
                    }
                    assert_eq!(h.finish(), expected, "len={len} chunk={chunk} seed={seed:#x}");
                }
            }
        }
    }
}

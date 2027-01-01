//! On-disk SPIR-V shader packs, Vulkan pipeline cache persistence, and title
//! pipeline recipe recording.
//!
//! Provides:
//! - [`GlslCompiler`]: trait abstracting GLSL-to-SPIR-V compilation so shader
//!   compiler backends plug into the Vulkan layer cleanly.
//! - [`xxh64`]: deterministic 64-bit XXH64 hash helper for pipeline and library
//!   cache keys.
//! - [`PipelineCache`]: manages per-title `VkPipelineCache` blobs under
//!   `hle_pipeline_cache/`, append-only `HSPK` SPIR-V packs under `hle_spirv/`
//!   (or `hle_spirv-vk11/` for Vulkan 1.1 SPIR-V 1.3), and per-title pipeline
//!   recipes under `hle_pipelines/` for prebuilding on subsequent boots.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ash::vk::{self, Handle};

use crate::shader::HleShaderStage;
use crate::vk::dev::VkDevice;

/// Compiler interface converting GLSL 4.50 source into SPIR-V words.
pub trait GlslCompiler: Send + Sync {
    /// Compiles GLSL `src` for `stage` into a SPIR-V word buffer.
    fn compile(&self, stage: HleShaderStage, src: &str) -> Result<Vec<u32>, String>;
}

const PACK_MAGIC: u32 = 0x4B50_5348; // "HSPK"
const PACK_VER: u32 = 1;
const SPV_MAGIC: u32 = 0x5650_5348; // "HSPV"
const RECIPE_MAGIC: u32 = 0x5052_4C48; // "HLRP"
const RECIPE_VER: u32 = 1;
const PACK_REC_BYTES: usize = 32;
const SAVE_INTERVAL: Duration = Duration::from_secs(60);

/// Computes the standard 64-bit XXH64 hash of `data` with `seed`.
#[must_use]
pub fn xxh64(data: &[u8], seed: u64) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    const P5: u64 = 0x27D4_EB2F_1656_67C5;

    let read_u64 = |slice: &[u8]| -> u64 {
        u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ])
    };
    let read_u32 =
        |slice: &[u8]| -> u32 { u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) };
    let round = |acc: u64, input: u64| -> u64 {
        acc.wrapping_add(input.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1)
    };
    let merge_round = |mut acc: u64, val: u64| -> u64 {
        let v = round(0, val);
        acc ^= v;
        acc.wrapping_mul(P1).wrapping_add(P4)
    };

    let len = data.len();
    let mut i = 0usize;
    let mut h = if len >= 32 {
        let mut v1 = seed.wrapping_add(P1).wrapping_add(P2);
        let mut v2 = seed.wrapping_add(P2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(P1);
        while i + 32 <= len {
            v1 = round(v1, read_u64(&data[i..i + 8]));
            v2 = round(v2, read_u64(&data[i + 8..i + 16]));
            v3 = round(v3, read_u64(&data[i + 16..i + 24]));
            v4 = round(v4, read_u64(&data[i + 24..i + 32]));
            i += 32;
        }
        let mut acc = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        acc = merge_round(acc, v1);
        acc = merge_round(acc, v2);
        acc = merge_round(acc, v3);
        merge_round(acc, v4)
    } else {
        seed.wrapping_add(P5)
    };

    h = h.wrapping_add(len as u64);

    while i + 8 <= len {
        let k1 = round(0, read_u64(&data[i..i + 8]));
        h ^= k1;
        h = h.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
        i += 8;
    }
    if i + 4 <= len {
        h ^= u64::from(read_u32(&data[i..i + 4])).wrapping_mul(P1);
        h = h.rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
        i += 4;
    }
    while i < len {
        h ^= u64::from(data[i]).wrapping_mul(P5);
        h = h.rotate_left(11).wrapping_mul(P1);
        i += 1;
    }

    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^= h >> 29;
    h = h.wrapping_mul(P3);
    h ^ (h >> 32)
}

fn fnv64(bytes: &[u8], mut h: u64) -> u64 {
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Computes the primary and secondary verification hashes for a GLSL shader in
/// the SPIR-V disk pack.
#[must_use]
pub fn spirv_cache_key(stage: HleShaderStage, src: &str) -> (u64, u64) {
    let bytes = src.as_bytes();
    let stage_u64 = match stage {
        HleShaderStage::Vertex => 0u64,
        HleShaderStage::Fragment => 1u64,
        HleShaderStage::Compute => 2u64,
    };
    let key = fnv64(bytes, 0xCBF2_9CE4_8422_2325) ^ stage_u64;
    let check = fnv64(bytes, 0x8422_2325_CBF2_9CE4);
    (key, check)
}

/// Configuration for initializing [`PipelineCache`].
#[derive(Clone, Debug, Default)]
pub struct PipelineCacheConfig {
    /// Base cache directory (`None` disables all disk reads and writes).
    pub base_dir: Option<PathBuf>,
    /// Active Xbox title ID.
    pub title_id: u32,
    /// XBE timestamp distinguishing builds of the same title.
    pub timedate: u32,
    /// `true` when targeting Vulkan 1.1 / SPIR-V 1.3 (`hle_spirv-vk11/`).
    pub vk11: bool,
    /// Optional filename suffix for pipeline recipe variants (e.g. `"-vi"`).
    pub variant: String,
}

/// Recorded pipeline key and optional vertex shader microcode for next-boot
/// prebuilding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineRecipe {
    /// Hash of `key_bytes`.
    pub key_hash: u64,
    /// Opaque serialized pipeline key (FF, VSH, PSH, and pipeline state).
    pub key_bytes: Vec<u8>,
    /// Vertex program hash (`0` for fixed-function draws).
    pub vsh_hash: u64,
    /// Optional 4-dword NV2A vertex shader microcode tokens.
    pub vsh_tokens: Vec<u32>,
}

/// Cache telemetry counters returned by [`PipelineCache::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineCacheStats {
    /// Number of SPIR-V disk cache hits.
    pub spv_hits: u64,
    /// Number of SPIR-V disk cache misses (compiled via [`GlslCompiler`]).
    pub spv_misses: u64,
    /// Total pipelines reported as compiled by the driver.
    pub compiled_pipelines: u64,
    /// `compiled_pipelines` value at the last `VkPipelineCache` flush.
    pub saved_pipelines: u64,
}

struct SpvEntry {
    src_len: u32,
    check: u64,
    words: Vec<u32>,
}

#[derive(Default)]
struct SpvPack {
    entries: HashMap<u64, SpvEntry>,
    file: Option<File>,
}

impl SpvPack {
    fn open(path: &Path) -> Self {
        let mut pack = Self::default();
        let bytes = fs::read(path).ok();
        let mut good_end = 0usize;

        if let Some(ref data) = bytes
            && data.len() >= 8
        {
            let magic = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
            let ver = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
            if magic == PACK_MAGIC && ver == PACK_VER {
                good_end = 8;
                while good_end + PACK_REC_BYTES <= data.len() {
                    let rec = &data[good_end..good_end + PACK_REC_BYTES];
                    let r_magic = u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
                    let src_len = u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]);
                    let key = u64::from_le_bytes([
                        rec[8], rec[9], rec[10], rec[11], rec[12], rec[13], rec[14], rec[15],
                    ]);
                    let check = u64::from_le_bytes([
                        rec[16], rec[17], rec[18], rec[19], rec[20], rec[21], rec[22], rec[23],
                    ]);
                    let nwords = u32::from_le_bytes([rec[24], rec[25], rec[26], rec[27]]) as usize;
                    let payload_bytes = nwords.saturating_mul(4);
                    let rec_end =
                        good_end.saturating_add(PACK_REC_BYTES).saturating_add(payload_bytes);
                    if r_magic != SPV_MAGIC
                        || nwords == 0
                        || nwords > (64 << 20)
                        || rec_end > data.len()
                    {
                        break;
                    }
                    let word_slice = &data[good_end + PACK_REC_BYTES..rec_end];
                    let mut words = Vec::with_capacity(nwords);
                    for &chunk in word_slice.as_chunks::<4>().0 {
                        words.push(u32::from_le_bytes(chunk));
                    }
                    pack.entries.insert(key, SpvEntry { src_len, check, words });
                    good_end = rec_end;
                }
            }
        }

        let need_rewrite = match bytes {
            None => true,
            Some(ref data) => good_end == 0 || good_end != data.len(),
        };
        if need_rewrite && let Ok(mut f) = File::create(path) {
            let mut hdr = [0u8; 8];
            hdr[0..4].copy_from_slice(&PACK_MAGIC.to_le_bytes());
            hdr[4..8].copy_from_slice(&PACK_VER.to_le_bytes());
            let _ = f.write_all(&hdr);
            if let Some(ref data) = bytes
                && good_end > 8
            {
                let _ = f.write_all(&data[8..good_end]);
            }
            let _ = f.flush();
        }

        pack.file = OpenOptions::new().append(true).open(path).ok();
        pack
    }

    fn find(&self, key: u64, check: u64, src_len: u32) -> Option<Vec<u32>> {
        let entry = self.entries.get(&key)?;
        if entry.src_len == src_len && entry.check == check {
            Some(entry.words.clone())
        } else {
            None
        }
    }

    fn insert(&mut self, key: u64, check: u64, src_len: u32, words: &[u32]) {
        if words.is_empty() {
            return;
        }
        if let Some(ref mut f) = self.file {
            let mut hdr = [0u8; PACK_REC_BYTES];
            hdr[0..4].copy_from_slice(&SPV_MAGIC.to_le_bytes());
            hdr[4..8].copy_from_slice(&src_len.to_le_bytes());
            hdr[8..16].copy_from_slice(&key.to_le_bytes());
            hdr[16..24].copy_from_slice(&check.to_le_bytes());
            hdr[24..28].copy_from_slice(&(words.len() as u32).to_le_bytes());
            let mut buf = Vec::with_capacity(PACK_REC_BYTES + words.len() * 4);
            buf.extend_from_slice(&hdr);
            for &w in words {
                buf.extend_from_slice(&w.to_le_bytes());
            }
            let _ = f.write_all(&buf);
            let _ = f.flush();
        }
        self.entries.insert(key, SpvEntry { src_len, check, words: words.to_vec() });
    }
}

#[derive(Default)]
struct SpvPacks {
    title: SpvPack,
    legacy: SpvPack,
}

#[derive(Default)]
struct RecipeStore {
    seen: HashSet<u64>,
    items: Vec<PipelineRecipe>,
    file: Option<File>,
}

impl RecipeStore {
    fn open(path: &Path) -> Self {
        let mut store = Self::default();
        let bytes = fs::read(path).ok();
        let mut good_end = 0usize;

        if let Some(ref data) = bytes
            && data.len() >= 8
        {
            let magic = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
            let ver = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
            if magic == RECIPE_MAGIC && ver == RECIPE_VER {
                good_end = 8;
                while good_end + 24 <= data.len() {
                    let hdr = &data[good_end..good_end + 24];
                    let key_hash = u64::from_le_bytes([
                        hdr[0], hdr[1], hdr[2], hdr[3], hdr[4], hdr[5], hdr[6], hdr[7],
                    ]);
                    let vsh_hash = u64::from_le_bytes([
                        hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
                    ]);
                    let key_len = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as usize;
                    let tok_len = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]) as usize;
                    let tok_bytes = tok_len.saturating_mul(4);
                    let rec_end = good_end
                        .saturating_add(24)
                        .saturating_add(key_len)
                        .saturating_add(tok_bytes);
                    if key_len > (1 << 20) || tok_len > (1 << 16) || rec_end > data.len() {
                        break;
                    }
                    let key_bytes = data[good_end + 24..good_end + 24 + key_len].to_vec();
                    let tok_slice = &data[good_end + 24 + key_len..rec_end];
                    let mut vsh_tokens = Vec::with_capacity(tok_len);
                    for &c in tok_slice.as_chunks::<4>().0 {
                        vsh_tokens.push(u32::from_le_bytes(c));
                    }
                    if store.seen.insert(key_hash) {
                        store.items.push(PipelineRecipe {
                            key_hash,
                            key_bytes,
                            vsh_hash,
                            vsh_tokens,
                        });
                    }
                    good_end = rec_end;
                }
            }
        }

        let need_rewrite = match bytes {
            None => true,
            Some(ref data) => good_end == 0 || good_end != data.len(),
        };
        if need_rewrite && let Ok(mut f) = File::create(path) {
            let mut hdr = [0u8; 8];
            hdr[0..4].copy_from_slice(&RECIPE_MAGIC.to_le_bytes());
            hdr[4..8].copy_from_slice(&RECIPE_VER.to_le_bytes());
            let _ = f.write_all(&hdr);
            if let Some(ref data) = bytes
                && good_end > 8
            {
                let _ = f.write_all(&data[8..good_end]);
            }
            let _ = f.flush();
        }

        store.file = OpenOptions::new().append(true).open(path).ok();
        store
    }

    fn record(&mut self, recipe: PipelineRecipe) {
        if !self.seen.insert(recipe.key_hash) {
            return;
        }
        if let Some(ref mut f) = self.file {
            let mut buf =
                Vec::with_capacity(24 + recipe.key_bytes.len() + recipe.vsh_tokens.len() * 4);
            buf.extend_from_slice(&recipe.key_hash.to_le_bytes());
            buf.extend_from_slice(&recipe.vsh_hash.to_le_bytes());
            buf.extend_from_slice(&(recipe.key_bytes.len() as u32).to_le_bytes());
            buf.extend_from_slice(&(recipe.vsh_tokens.len() as u32).to_le_bytes());
            buf.extend_from_slice(&recipe.key_bytes);
            for &t in &recipe.vsh_tokens {
                buf.extend_from_slice(&t.to_le_bytes());
            }
            let _ = f.write_all(&buf);
            let _ = f.flush();
        }
        self.items.push(recipe);
    }
}

struct PeriodicSave {
    dev: Arc<VkDevice>,
    path: PathBuf,
    added: u64,
}

#[derive(Default)]
struct SaverQueue {
    writes: VecDeque<(PathBuf, Vec<u8>)>,
    periodic: Option<PeriodicSave>,
    busy: bool,
    stop: bool,
}

struct SaverShared {
    mu: Mutex<SaverQueue>,
    cv: Condvar,
    vk_cache: Arc<AtomicU64>,
    live_mu: Arc<Mutex<()>>,
    saved: Arc<AtomicU64>,
    last_save: Arc<Mutex<Instant>>,
}

fn atomic_write_blob(path: &Path, bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    let tmp = path.with_extension("bin.tmp");
    if fs::write(&tmp, bytes).is_ok() {
        let _ = fs::rename(&tmp, path);
    }
}

fn snapshot_vk_cache(dev: &VkDevice, vk_cache: &AtomicU64, live_mu: &Mutex<()>) -> Option<Vec<u8>> {
    if dev.is_lost() {
        return None;
    }
    let copy = {
        let _live = match live_mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let live_cache = vk::PipelineCache::from_raw(vk_cache.load(Ordering::Acquire));
        if live_cache == vk::PipelineCache::null() || dev.is_lost() {
            return None;
        }
        // Merge into an ephemeral copy under `live_mu` so serialization below
        // does not contend with live cache destruction or render-thread lookups.
        let empty_ci = vk::PipelineCacheCreateInfo::default();
        // SAFETY: Creating a temporary empty pipeline cache on `dev`.
        let Ok(copy) = (unsafe { dev.device().create_pipeline_cache(&empty_ci, None) }) else {
            return None;
        };
        let srcs = [live_cache];
        // SAFETY: Both `copy` and `live_cache` belong to `dev` and `live_mu` is held.
        let merged = unsafe { dev.device().merge_pipeline_caches(copy, &srcs) }.is_ok();
        if !merged {
            // SAFETY: Cleaning up unused ephemeral cache on merge failure.
            unsafe {
                dev.device().destroy_pipeline_cache(copy, None);
            }
            return None;
        }
        copy
    };
    // SAFETY: `copy` is owned exclusively by this call on `dev`.
    let data = unsafe { dev.device().get_pipeline_cache_data(copy) }.ok();
    // SAFETY: `copy` is no longer referenced.
    unsafe {
        dev.device().destroy_pipeline_cache(copy, None);
    }
    data.filter(|b| !b.is_empty())
}

fn saver_thread_loop(shared: Arc<SaverShared>) {
    enum Work {
        Write(PathBuf, Vec<u8>),
        Periodic(PeriodicSave),
    }

    loop {
        let work = {
            let mut q = match shared.mu.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            loop {
                if let Some((path, bytes)) = q.writes.pop_front() {
                    q.busy = true;
                    break Some(Work::Write(path, bytes));
                }
                if let Some(per) = q.periodic.take() {
                    q.busy = true;
                    break Some(Work::Periodic(per));
                }
                if q.stop {
                    break None;
                }
                q = match shared.cv.wait(q) {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
            }
        };

        let Some(job) = work else {
            return;
        };
        match job {
            Work::Write(path, bytes) => {
                atomic_write_blob(&path, &bytes);
            }
            Work::Periodic(per) => {
                if let Some(bytes) = snapshot_vk_cache(&per.dev, &shared.vk_cache, &shared.live_mu)
                {
                    atomic_write_blob(&per.path, &bytes);
                    shared.saved.store(per.added, Ordering::Release);
                    if let Ok(mut last) = shared.last_save.lock() {
                        *last = Instant::now();
                    }
                }
            }
        }

        let mut q = match shared.mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        q.busy = false;
        if q.writes.is_empty() && q.periodic.is_none() {
            shared.cv.notify_all();
        }
    }
}

/// Per-title Vulkan pipeline cache, SPIR-V shader disk cache, and pipeline
/// recipe recorder.
pub struct PipelineCache {
    vk_cache: Arc<AtomicU64>,
    had_initial_blob: AtomicBool,
    live_mu: Arc<Mutex<()>>,
    blob_path: Option<PathBuf>,
    packs: Mutex<SpvPacks>,
    recipes: Mutex<RecipeStore>,
    added: AtomicU64,
    saved: Arc<AtomicU64>,
    spv_hits: AtomicU64,
    spv_misses: AtomicU64,
    last_save: Arc<Mutex<Instant>>,
    saver: Arc<SaverShared>,
    saver_thread: Mutex<Option<JoinHandle<()>>>,
}

impl PipelineCache {
    /// Initializes the Vulkan `VkPipelineCache`, SPIR-V packs, and recipe store
    /// for the configured title.
    #[must_use]
    pub fn load(dev: &VkDevice, mut config: PipelineCacheConfig) -> Self {
        let mark = dev.shader_mark();
        if mark != 0 {
            config.variant.push_str(&format!("-m{mark:08x}"));
        }
        let cache = Self::load_disk_only(config);

        let initial_data =
            cache.blob_path.as_ref().and_then(|p| fs::read(p).ok()).unwrap_or_default();

        let ci = vk::PipelineCacheCreateInfo::default().initial_data(&initial_data);
        // SAFETY: `ci` borrows `initial_data` for the duration of the call.
        let (vk_cache, loaded_blob) = match unsafe { dev.device().create_pipeline_cache(&ci, None) }
        {
            Ok(c) => (c, !initial_data.is_empty()),
            Err(_) if !initial_data.is_empty() => {
                let empty_ci = vk::PipelineCacheCreateInfo::default();
                // SAFETY: Fallback creation of an empty pipeline cache when
                // the driver rejects an outdated disk blob.
                (
                    unsafe { dev.device().create_pipeline_cache(&empty_ci, None) }
                        .unwrap_or(vk::PipelineCache::null()),
                    false,
                )
            }
            Err(_) => (vk::PipelineCache::null(), false),
        };
        cache.had_initial_blob.store(loaded_blob, Ordering::Release);
        cache.vk_cache.store(vk_cache.as_raw(), Ordering::Release);
        cache
    }

    /// Initializes only the disk-backed SPIR-V packs and pipeline recipe store
    /// without creating a `VkPipelineCache` handle (useful for tests and
    /// offline tools).
    #[must_use]
    pub fn load_disk_only(config: PipelineCacheConfig) -> Self {
        let mut blob_path = None;
        let mut packs = SpvPacks::default();
        let mut recipes = RecipeStore::default();

        if let Some(ref base) = config.base_dir {
            let spv_dir = base.join(if config.vk11 { "hle_spirv-vk11" } else { "hle_spirv" });
            let pcache_dir = base.join("hle_pipeline_cache");
            let recipe_dir = base.join("hle_pipelines");

            let _ = fs::create_dir_all(&spv_dir);
            let _ = fs::create_dir_all(&pcache_dir);
            let _ = fs::create_dir_all(&recipe_dir);

            blob_path =
                Some(pcache_dir.join(format!("{:08x}{}.bin", config.title_id, config.variant)));
            packs.legacy = SpvPack::open(&spv_dir.join("legacy.pack"));
            packs.title = SpvPack::open(&spv_dir.join(format!("{:08x}.pack", config.title_id)));

            let recipe_name =
                format!("{:08x}-{:08x}{}.bin", config.title_id, config.timedate, config.variant);
            recipes = RecipeStore::open(&recipe_dir.join(recipe_name));
        }

        let vk_cache = Arc::new(AtomicU64::new(vk::PipelineCache::null().as_raw()));
        let live_mu = Arc::new(Mutex::new(()));
        let saved = Arc::new(AtomicU64::new(0));
        let last_save = Arc::new(Mutex::new(Instant::now()));
        let saver = Arc::new(SaverShared {
            mu: Mutex::new(SaverQueue::default()),
            cv: Condvar::new(),
            vk_cache: Arc::clone(&vk_cache),
            live_mu: Arc::clone(&live_mu),
            saved: Arc::clone(&saved),
            last_save: Arc::clone(&last_save),
        });

        Self {
            vk_cache,
            had_initial_blob: AtomicBool::new(false),
            live_mu,
            blob_path,
            packs: Mutex::new(packs),
            recipes: Mutex::new(recipes),
            added: AtomicU64::new(0),
            saved,
            spv_hits: AtomicU64::new(0),
            spv_misses: AtomicU64::new(0),
            last_save,
            saver,
            saver_thread: Mutex::new(None),
        }
    }

    /// Returns the underlying `VkPipelineCache` handle (`vk::PipelineCache::null()`
    /// if created via [`Self::load_disk_only`] or already destroyed).
    #[inline]
    #[must_use]
    pub fn vk_cache(&self) -> vk::PipelineCache {
        vk::PipelineCache::from_raw(self.vk_cache.load(Ordering::Acquire))
    }

    /// Returns `true` if a non-empty on-disk `VkPipelineCache` blob was loaded
    /// at startup (making `cache_only` probes likely to hit).
    #[inline]
    #[must_use]
    pub fn has_warm_cache(&self) -> bool {
        self.had_initial_blob.load(Ordering::Relaxed)
    }

    /// Records that the driver compiled a new pipeline into the Vulkan cache
    /// (marking it dirty for the next save).
    #[inline]
    pub fn note_compiled(&self) {
        self.added.fetch_add(1, Ordering::AcqRel);
    }

    fn ensure_saver_started(&self) {
        let mut slot = match self.saver_thread.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if slot.is_some() {
            return;
        }
        let shared = Arc::clone(&self.saver);
        if let Ok(handle) = thread::Builder::new().name("hle.pcache".to_owned()).spawn(move || {
            saver_thread_loop(shared);
        }) {
            *slot = Some(handle);
        }
    }

    /// Queues an atomic write of `bytes` to `path` on the background saver
    /// thread, replacing any not-yet-started queued write to the same `path`.
    pub fn queue_disk_write(&self, path: PathBuf, bytes: Vec<u8>) {
        if bytes.is_empty() {
            return;
        }
        self.ensure_saver_started();
        let mut q = match self.saver.mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if q.stop {
            drop(q);
            atomic_write_blob(&path, &bytes);
            return;
        }
        if let Some(existing) = q.writes.iter_mut().find(|(p, _)| *p == path) {
            existing.1 = bytes;
        } else {
            q.writes.push_back((path, bytes));
        }
        self.saver.cv.notify_one();
    }

    /// Waits up to `timeout` for all queued background pipeline-cache writes
    /// to finish, returning `true` if every write completed.
    #[must_use]
    pub fn wait_writes(&self, timeout: Duration) -> bool {
        let deadline = Instant::now().checked_add(timeout);
        let mut q = match self.saver.mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        while q.busy || q.periodic.is_some() || !q.writes.is_empty() {
            let Some(rem) = deadline.and_then(|d| d.checked_duration_since(Instant::now())) else {
                break;
            };
            if rem.is_zero() {
                break;
            }
            let (guard, _) = match self.saver.cv.wait_timeout(q, rem) {
                Ok(r) => r,
                Err(p) => p.into_inner(),
            };
            q = guard;
        }
        !q.busy && q.periodic.is_none() && q.writes.is_empty()
    }

    fn stop_saver(&self) {
        {
            let mut q = match self.saver.mu.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            q.stop = true;
            self.saver.cv.notify_all();
        }
        let handle = match self.saver_thread.lock() {
            Ok(mut g) => g.take(),
            Err(p) => p.into_inner().take(),
        };
        if let Some(h) = handle {
            let _ = h.join();
        }
    }

    /// Saves the `VkPipelineCache` blob to disk when new pipelines were
    /// compiled since the last save and either `force` is `true` or at least
    /// 60 seconds have elapsed, offloading disk I/O to the background saver
    /// thread.
    pub fn save(&self, dev: &VkDevice, force: bool) {
        let Some(ref path) = self.blob_path else {
            return;
        };
        if self.vk_cache() == vk::PipelineCache::null() || dev.is_lost() {
            return;
        }
        let added = self.added.load(Ordering::Acquire);
        let saved = self.saved.load(Ordering::Acquire);
        if added == saved {
            return;
        }
        if !force
            && let Ok(last) = self.last_save.lock()
            && last.elapsed() < SAVE_INTERVAL
        {
            return;
        }
        if let Some(bytes) = snapshot_vk_cache(dev, &self.vk_cache, &self.live_mu) {
            self.saved.store(added, Ordering::Release);
            if let Ok(mut last) = self.last_save.lock() {
                *last = Instant::now();
            }
            self.queue_disk_write(path.clone(), bytes);
        }
    }

    /// Non-blocking pipeline-cache save using a shared [`Arc<VkDevice>`].
    ///
    /// For periodic saves (`force == false`), both Vulkan cache serialization
    /// and disk I/O run entirely on the background saver thread so the render
    /// thread never stalls. For forced saves (`force == true`), snapshots the
    /// current cache immediately and queues the disk write.
    pub fn save_async(&self, dev: &Arc<VkDevice>, force: bool) {
        let Some(ref path) = self.blob_path else {
            return;
        };
        if self.vk_cache() == vk::PipelineCache::null() || dev.is_lost() {
            return;
        }
        let added = self.added.load(Ordering::Acquire);
        let saved = self.saved.load(Ordering::Acquire);
        if added == saved {
            return;
        }
        if force {
            if let Some(bytes) = snapshot_vk_cache(dev, &self.vk_cache, &self.live_mu) {
                self.saved.store(added, Ordering::Release);
                if let Ok(mut last) = self.last_save.lock() {
                    *last = Instant::now();
                }
                self.queue_disk_write(path.clone(), bytes);
            }
            return;
        }
        if let Ok(last) = self.last_save.lock()
            && last.elapsed() < SAVE_INTERVAL
        {
            return;
        }
        self.ensure_saver_started();
        let mut q = match self.saver.mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if q.stop || q.busy || q.periodic.is_some() || !q.writes.is_empty() {
            return;
        }
        q.periodic = Some(PeriodicSave { dev: Arc::clone(dev), path: path.clone(), added });
        if let Ok(mut last) = self.last_save.lock() {
            *last = Instant::now();
        }
        self.saver.cv.notify_one();
    }

    /// Looks up cached SPIR-V words for `(stage, src)` without invoking a
    /// compiler on a miss.
    #[must_use]
    pub fn peek_spirv(&self, stage: HleShaderStage, src: &str) -> Option<Vec<u32>> {
        let (key, check) = spirv_cache_key(stage, src);
        let src_len = u32::try_from(src.len()).ok()?;
        let found = self.packs.lock().ok().and_then(|p| {
            p.title.find(key, check, src_len).or_else(|| p.legacy.find(key, check, src_len))
        });
        if found.is_some() {
            self.spv_hits.fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    /// Returns SPIR-V words for `(stage, src)`, compiling via `compiler` and
    /// persisting to the title pack on a cache miss.
    pub fn compile_cached(
        &self,
        compiler: &dyn GlslCompiler,
        stage: HleShaderStage,
        src: &str,
    ) -> Result<Vec<u32>, String> {
        if let Some(words) = self.peek_spirv(stage, src) {
            return Ok(words);
        }
        let words = compiler.compile(stage, src)?;
        self.spv_misses.fetch_add(1, Ordering::Relaxed);
        if !words.is_empty()
            && let Ok(src_len) = u32::try_from(src.len())
        {
            let (key, check) = spirv_cache_key(stage, src);
            if let Ok(mut p) = self.packs.lock() {
                p.title.insert(key, check, src_len, &words);
            }
        }
        Ok(words)
    }

    /// Records a pipeline recipe for next-boot prebuilding (deduplicated by
    /// `recipe.key_hash`).
    pub fn record_recipe(&self, recipe: PipelineRecipe) {
        if let Ok(mut r) = self.recipes.lock() {
            r.record(recipe);
        }
    }

    /// Returns a snapshot of all recorded pipeline recipes for this title.
    #[must_use]
    pub fn read_recipes(&self) -> Vec<PipelineRecipe> {
        self.recipes.lock().map_or_else(|_| Vec::new(), |r| r.items.clone())
    }

    /// Returns cache hit/miss and pipeline compilation counters.
    #[must_use]
    pub fn stats(&self) -> PipelineCacheStats {
        PipelineCacheStats {
            spv_hits: self.spv_hits.load(Ordering::Relaxed),
            spv_misses: self.spv_misses.load(Ordering::Relaxed),
            compiled_pipelines: self.added.load(Ordering::Relaxed),
            saved_pipelines: self.saved.load(Ordering::Relaxed),
        }
    }

    /// Forces a final cache flush, drains and joins the background saver
    /// thread, and atomically destroys the `VkPipelineCache` handle so
    /// concurrent callers observe `null()` and double-destruction is
    /// impossible.
    ///
    /// # Safety
    ///
    /// No concurrent pipeline creation may still use [`Self::vk_cache`].
    pub unsafe fn destroy_shared(&self, dev: &VkDevice) {
        self.save(dev, true);
        let _ = self.wait_writes(Duration::from_secs(5));
        self.stop_saver();
        let _live = match self.live_mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let raw = self.vk_cache.swap(vk::PipelineCache::null().as_raw(), Ordering::AcqRel);
        let vk_cache = vk::PipelineCache::from_raw(raw);
        if vk_cache != vk::PipelineCache::null() {
            // SAFETY: Caller guarantees no pipeline creations are using `vk_cache`
            // and `swap` guarantees single destruction.
            unsafe {
                dev.device().destroy_pipeline_cache(vk_cache, None);
            }
        }
    }

    /// Forces a final cache flush and destroys the `VkPipelineCache` handle.
    ///
    /// # Safety
    ///
    /// No concurrent pipeline creation may still use [`Self::vk_cache`].
    pub unsafe fn destroy(&mut self, dev: &VkDevice) {
        // SAFETY: Caller contract matches `destroy_shared`.
        unsafe {
            self.destroy_shared(dev);
        }
    }
}

impl Drop for PipelineCache {
    fn drop(&mut self) {
        let _ = self.wait_writes(Duration::from_secs(5));
        self.stop_saver();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    struct MockCompiler {
        calls: AtomicUsize,
    }

    impl GlslCompiler for MockCompiler {
        fn compile(&self, stage: HleShaderStage, src: &str) -> Result<Vec<u32>, String> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let h = xxh64(src.as_bytes(), stage as u64);
            Ok(vec![0x0723_0203, h as u32, (h >> 32) as u32])
        }
    }

    #[test]
    fn xxh64_matches_reference_test_vectors() {
        assert_eq!(xxh64(b"", 0), 0xEF46_DB37_51D8_E999);
        assert_eq!(xxh64(b"abc", 0), 0x44BC_2CF5_AD77_0999);
        let long: Vec<u8> = (0u8..100).collect();
        assert_ne!(xxh64(&long, 0), xxh64(&long, 1));
    }

    #[test]
    fn spirv_pack_and_recipes_roundtrip_on_disk() {
        let dir = std::env::temp_dir().join(format!("xb_gpu_pcache_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let cfg = PipelineCacheConfig {
            base_dir: Some(dir.clone()),
            title_id: 0x4D53_0004,
            timedate: 0x3BD0_1234,
            vk11: false,
            variant: "-vi".to_owned(),
        };

        let compiler = MockCompiler { calls: AtomicUsize::new(0) };
        let vs_src = "#version 450\nvoid main() { gl_Position = vec4(0.0); }\n";
        let fs_src =
            "#version 450\nlayout(location=0) out vec4 o; void main() { o = vec4(1.0); }\n";

        {
            let pc = PipelineCache::load_disk_only(cfg.clone());
            assert!(pc.peek_spirv(HleShaderStage::Vertex, vs_src).is_none());
            let spv_v = pc.compile_cached(&compiler, HleShaderStage::Vertex, vs_src).unwrap();
            let spv_f = pc.compile_cached(&compiler, HleShaderStage::Fragment, fs_src).unwrap();
            assert_eq!(compiler.calls.load(Ordering::Relaxed), 2);
            // Second lookup hits in-memory pack.
            assert_eq!(
                pc.compile_cached(&compiler, HleShaderStage::Vertex, vs_src).unwrap(),
                spv_v
            );
            assert_eq!(compiler.calls.load(Ordering::Relaxed), 2);
            assert_eq!(pc.stats().spv_hits, 1);
            assert_eq!(pc.stats().spv_misses, 2);
            assert_eq!(spv_f[0], 0x0723_0203);

            pc.record_recipe(PipelineRecipe {
                key_hash: 0x1122_3344_5566_7788,
                key_bytes: vec![1, 2, 3, 4],
                vsh_hash: 0xAABB_CCDD,
                vsh_tokens: vec![0x10, 0x20, 0x30, 0x40],
            });
            // Duplicate hash ignored.
            pc.record_recipe(PipelineRecipe {
                key_hash: 0x1122_3344_5566_7788,
                key_bytes: vec![9, 9],
                vsh_hash: 0,
                vsh_tokens: Vec::new(),
            });
        }

        // Reopen on disk and confirm zero compiler calls needed.
        let pc2 = PipelineCache::load_disk_only(cfg);
        let spv_v2 = pc2.compile_cached(&compiler, HleShaderStage::Vertex, vs_src).unwrap();
        let spv_f2 = pc2.compile_cached(&compiler, HleShaderStage::Fragment, fs_src).unwrap();
        assert_eq!(compiler.calls.load(Ordering::Relaxed), 2);
        assert_eq!(spv_v2[0], 0x0723_0203);
        assert_eq!(spv_f2[0], 0x0723_0203);

        let recipes = pc2.read_recipes();
        assert_eq!(recipes.len(), 1);
        assert_eq!(recipes[0].key_bytes, vec![1, 2, 3, 4]);
        assert_eq!(recipes[0].vsh_tokens, vec![0x10, 0x20, 0x30, 0x40]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn async_pcache_saver_coalesces_writes_and_joins_cleanly_on_drop() {
        let dir =
            std::env::temp_dir().join(format!("xb_gpu_pcache_async_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let target = dir.join("title.bin");

        {
            let pc = PipelineCache::load_disk_only(PipelineCacheConfig {
                base_dir: Some(dir.clone()),
                title_id: 0x1234_5678,
                timedate: 1,
                vk11: false,
                variant: String::new(),
            });
            pc.queue_disk_write(target.clone(), vec![1, 2, 3, 4]);
            pc.queue_disk_write(target.clone(), vec![9, 8, 7, 6, 5]);
            assert!(pc.wait_writes(Duration::from_secs(2)));
        }
        assert_eq!(fs::read(&target).unwrap(), vec![9, 8, 7, 6, 5]);
        let _ = fs::remove_dir_all(&dir);
    }
}

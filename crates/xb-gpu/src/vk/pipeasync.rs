//! Asynchronous pipeline compilation worker pool and title prebuilder.
//!
//! Compiles Vulkan graphics pipelines on background worker threads while the
//! render thread continues drawing (skipping draws in [`PipeMode::Async`] or
//! drawing with uber-shader stand-ins in [`PipeMode::Hybrid`]), and prebuilds
//! recorded [`PipelineRecipe`]s in parallel at title startup with live
//! `(done, total)` progress reporting.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use ash::vk;

use crate::vk::gpl::PipeBuildResult;
use crate::vk::pcache::PipelineRecipe;

/// Default number of background asynchronous pipeline compiler threads.
pub const PIPE_WORKERS: usize = 2;

/// Maximum queued background pipeline jobs before new requests are dropped.
pub const PIPE_QUEUE_MAX: usize = 1024;

/// Maximum threads used during startup pipeline prebuilding.
pub const PIPE_PREBUILD_THREADS: usize = 6;

/// High-level pipeline compilation mode selected by user settings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PipeMode {
    /// Compile pipelines synchronously on the render thread when first needed.
    Sync,
    /// Compile pipelines asynchronously on worker threads; skip draws until
    /// ready.
    Async,
    /// Compile pipelines asynchronously while rendering immediately with
    /// uber-shader stand-ins.
    #[default]
    Hybrid,
}

/// Effective pipeline compilation options passed into [`PipeAsync`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipeOptions {
    /// Enable asynchronous worker compilation.
    pub async_compile: bool,
    /// Prebuild recorded title recipes before starting emulation.
    pub prebuild: bool,
    /// Use uber-shader stand-ins while specialized pipelines compile.
    pub hybrid: bool,
}

impl Default for PipeOptions {
    fn default() -> Self {
        Self::from_mode(PipeMode::Hybrid, true)
    }
}

impl PipeOptions {
    /// Builds [`PipeOptions`] from a [`PipeMode`] and `prebuild` toggle.
    #[must_use]
    pub const fn from_mode(mode: PipeMode, prebuild: bool) -> Self {
        match mode {
            PipeMode::Sync => Self { async_compile: false, prebuild, hybrid: false },
            PipeMode::Async => Self { async_compile: true, prebuild, hybrid: false },
            PipeMode::Hybrid => Self { async_compile: false, prebuild, hybrid: true },
        }
    }
}

/// Pipeline build job submitted to [`PipeAsync::queue`].
#[derive(Clone, Debug)]
pub struct PipeJob {
    /// 64-bit pipeline key hash.
    pub hash: u64,
    /// Serialized pipeline key bytes passed to the builder closure.
    pub key_bytes: Vec<u8>,
    /// Vertex shader program hash (`0` for fixed-function draws).
    pub vsh_hash: u64,
    /// Optional 4-dword NV2A vertex shader microcode tokens.
    pub vsh_tokens: Vec<u32>,
}

/// Completed pipeline build returned by [`PipeAsync::take_done`].
#[derive(Clone, Debug)]
pub struct PipeDone {
    /// 64-bit pipeline key hash.
    pub hash: u64,
    /// Built `VkPipeline` handle (`vk::Pipeline::null()` on failure).
    pub pipeline: vk::Pipeline,
    /// Build outcome.
    pub result: PipeBuildResult,
    /// Recipe to record when `result == PipeBuildResult::Ok`.
    pub recipe: Option<PipelineRecipe>,
}

/// Thread-safe builder callback invoked on worker and prebuild threads.
///
/// Arguments are `(key_bytes, vsh_tokens, cache_only)`.
pub type PipeBuildFn =
    Arc<dyn Fn(&[u8], &[u32], bool) -> (PipeBuildResult, vk::Pipeline) + Send + Sync>;

/// Optional yield predicate checked by worker threads before starting a new
/// job (returns `true` while the render thread is actively compiling).
pub type PipeYieldFn = Arc<dyn Fn() -> bool + Send + Sync>;

struct QueueState {
    pending: VecDeque<PipeJob>,
    done: VecDeque<PipeDone>,
    stop: bool,
    yield_fn: Option<PipeYieldFn>,
}

struct Shared {
    mu: Mutex<QueueState>,
    cv: Condvar,
    inflight: AtomicU32,
    ready: AtomicU32,
    pb_done: AtomicU32,
    pb_total: AtomicU32,
}

/// Background pipeline compiler pool and startup prebuilder.
pub struct PipeAsync {
    async_on: bool,
    prebuild_on: bool,
    hybrid_on: bool,
    nocache: bool,
    shared: Arc<Shared>,
    builder: PipeBuildFn,
    workers: Vec<JoinHandle<()>>,
    stopped: AtomicBool,
}

impl PipeAsync {
    /// Creates a new [`PipeAsync`] coordinator with the given options,
    /// `interpreters_available` flag, and thread-safe pipeline `builder`.
    ///
    /// Respects `XBASED_HLE_ASYNCPIPE`, `XBASED_HLE_PREBUILD`, and
    /// `XBASED_HLE_NOCACHE` environment overrides. When `options.hybrid` is
    /// requested but `interpreters_available` is `false`, automatically falls
    /// back to asynchronous compilation.
    #[must_use]
    pub fn new(options: PipeOptions, interpreters_available: bool, builder: PipeBuildFn) -> Self {
        let env_flag = |name: &str| -> Option<bool> {
            std::env::var(name).ok().filter(|v| !v.is_empty()).map(|v| v.trim() != "0")
        };

        let hybrid_on = options.hybrid && interpreters_available;
        let async_default = options.async_compile || (options.hybrid && !hybrid_on);
        let async_on = env_flag("XBASED_HLE_ASYNCPIPE").unwrap_or(async_default);
        let prebuild_on = env_flag("XBASED_HLE_PREBUILD").unwrap_or(options.prebuild);
        let nocache = env_flag("XBASED_HLE_NOCACHE").unwrap_or(false);

        Self {
            async_on,
            prebuild_on,
            hybrid_on,
            nocache,
            shared: Arc::new(Shared {
                mu: Mutex::new(QueueState {
                    pending: VecDeque::new(),
                    done: VecDeque::new(),
                    stop: false,
                    yield_fn: None,
                }),
                cv: Condvar::new(),
                inflight: AtomicU32::new(0),
                ready: AtomicU32::new(0),
                pb_done: AtomicU32::new(0),
                pb_total: AtomicU32::new(0),
            }),
            builder,
            workers: Vec::new(),
            stopped: AtomicBool::new(false),
        }
    }

    /// Returns the effective [`PipeMode`].
    #[must_use]
    pub const fn mode(&self) -> PipeMode {
        if self.hybrid_on {
            PipeMode::Hybrid
        } else if self.async_on {
            PipeMode::Async
        } else {
            PipeMode::Sync
        }
    }

    /// Returns `true` when asynchronous worker compilation is active.
    #[inline]
    #[must_use]
    pub const fn is_async(&self) -> bool {
        self.async_on
    }

    /// Returns `true` when hybrid uber-shader stand-ins are active.
    #[inline]
    #[must_use]
    pub const fn is_hybrid(&self) -> bool {
        self.hybrid_on
    }

    /// Returns `true` when startup prebuilding is enabled.
    #[inline]
    #[must_use]
    pub const fn is_prebuild(&self) -> bool {
        self.prebuild_on
    }

    /// Returns `true` when disk caches are disabled by `XBASED_HLE_NOCACHE=1`.
    #[inline]
    #[must_use]
    pub const fn is_nocache(&self) -> bool {
        self.nocache
    }

    /// Installs or clears the worker yield predicate.
    pub fn set_yield(&self, pred: Option<PipeYieldFn>) {
        if let Ok(mut st) = self.shared.mu.lock() {
            st.yield_fn = pred;
        }
    }

    /// Returns the number of queued + running background pipeline builds.
    #[inline]
    #[must_use]
    pub fn inflight(&self) -> u32 {
        self.shared.inflight.load(Ordering::Acquire)
    }

    /// Queues a pipeline build on the background worker pool.
    ///
    /// Lazily spawns [`PIPE_WORKERS`] joinable worker threads on the first
    /// call. Returns `false` if the queue is full or the pool is shutting down.
    pub fn queue(&mut self, job: PipeJob) -> bool {
        if self.stopped.load(Ordering::Acquire) {
            return false;
        }
        if self.workers.is_empty() {
            self.spawn_workers();
        }
        let mut st = match self.shared.mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if st.stop || st.pending.len() >= PIPE_QUEUE_MAX {
            return false;
        }
        st.pending.push_back(job);
        self.shared.inflight.fetch_add(1, Ordering::AcqRel);
        self.shared.cv.notify_one();
        true
    }

    /// Pops one completed background pipeline build if ready.
    #[must_use]
    pub fn take_done(&self) -> Option<PipeDone> {
        if self.shared.ready.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut st = match self.shared.mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let done = st.done.pop_front()?;
        self.shared.ready.fetch_sub(1, Ordering::AcqRel);
        self.shared.inflight.fetch_sub(1, Ordering::AcqRel);
        Some(done)
    }

    /// Prebuilds up to `max` recorded title recipes in parallel across up to
    /// [`PIPE_PREBUILD_THREADS`] threads, returning every successfully built
    /// `(key_hash, vk::Pipeline)` pair.
    pub fn prebuild(&self, recipes: &[PipelineRecipe], max: usize) -> Vec<(u64, vk::Pipeline)> {
        if !self.prebuild_on || self.nocache || recipes.is_empty() || max == 0 {
            return Vec::new();
        }
        let count = recipes.len().min(max);
        let slice = &recipes[..count];
        let next = AtomicU32::new(0);
        self.shared.pb_done.store(0, Ordering::Release);
        self.shared.pb_total.store(count as u32, Ordering::Release);

        let nthreads = PIPE_PREBUILD_THREADS.min(count).max(1);
        let results: Mutex<Vec<(u64, vk::Pipeline)>> = Mutex::new(Vec::with_capacity(count));

        thread::scope(|scope| {
            for _ in 0..nthreads {
                scope.spawn(|| {
                    loop {
                        let idx = next.fetch_add(1, Ordering::AcqRel) as usize;
                        if idx >= count {
                            break;
                        }
                        let rec = &slice[idx];
                        let (mut res, mut pipe) =
                            (self.builder)(&rec.key_bytes, &rec.vsh_tokens, true);
                        if res == PipeBuildResult::CompileRequired {
                            let (r2, p2) = (self.builder)(&rec.key_bytes, &rec.vsh_tokens, false);
                            res = r2;
                            pipe = p2;
                        }
                        if res == PipeBuildResult::Ok
                            && pipe != vk::Pipeline::null()
                            && let Ok(mut out) = results.lock()
                        {
                            out.push((rec.key_hash, pipe));
                        }
                        self.shared.pb_done.fetch_add(1, Ordering::AcqRel);
                    }
                });
            }
        });

        self.shared.pb_total.store(0, Ordering::Release);
        self.shared.pb_done.store(0, Ordering::Release);
        results.into_inner().unwrap_or_default()
    }

    /// Returns `(done, total)` for an active startup prebuild (`(0, 0)` when
    /// idle).
    #[must_use]
    pub fn progress(&self) -> (u32, u32) {
        let total = self.shared.pb_total.load(Ordering::Acquire);
        let done = if total > 0 { self.shared.pb_done.load(Ordering::Acquire) } else { 0 };
        (done, total)
    }

    /// Signals all worker threads to stop and joins them cleanly.
    pub fn shutdown(&mut self) {
        if self.stopped.swap(true, Ordering::AcqRel) {
            return;
        }
        {
            let mut st = match self.shared.mu.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            st.stop = true;
            st.pending.clear();
            self.shared.cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }

    fn spawn_workers(&mut self) {
        let count = thread::available_parallelism()
            .map_or(PIPE_WORKERS, |n| n.get().saturating_sub(2).clamp(PIPE_WORKERS, 4));
        for idx in 0..count {
            let shared = Arc::clone(&self.shared);
            let builder = Arc::clone(&self.builder);
            let name = format!("hle.pipe.{idx}");
            if let Ok(handle) = thread::Builder::new().name(name).spawn(move || {
                worker_loop(&shared, &builder);
            }) {
                self.workers.push(handle);
            }
        }
    }
}

impl Drop for PipeAsync {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn worker_loop(shared: &Shared, builder: &PipeBuildFn) {
    loop {
        let job = {
            let mut st = match shared.mu.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            loop {
                if st.stop {
                    return;
                }
                let yielding = st.yield_fn.as_ref().is_some_and(|f| f());
                if !st.pending.is_empty() && !yielding {
                    break st.pending.pop_front();
                }
                if yielding {
                    let (g, _) = match shared.cv.wait_timeout(st, Duration::from_millis(2)) {
                        Ok(r) => r,
                        Err(p) => p.into_inner(),
                    };
                    st = g;
                } else {
                    st = match shared.cv.wait(st) {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                }
            }
        };

        let Some(job) = job else {
            continue;
        };
        let (result, pipeline) = builder(&job.key_bytes, &job.vsh_tokens, false);
        let recipe = (result == PipeBuildResult::Ok).then_some(PipelineRecipe {
            key_hash: job.hash,
            key_bytes: job.key_bytes,
            vsh_hash: job.vsh_hash,
            vsh_tokens: job.vsh_tokens,
        });

        let mut st = match shared.mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        st.done.push_back(PipeDone { hash: job.hash, pipeline, result, recipe });
        shared.ready.fetch_add(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use ash::vk::Handle;

    use super::*;

    #[test]
    fn async_workers_and_prebuild_complete_and_join_cleanly() {
        let builder: PipeBuildFn = Arc::new(|key, _tok, cache_only| {
            if cache_only && key.first() == Some(&1) {
                return (PipeBuildResult::CompileRequired, vk::Pipeline::null());
            }
            let raw = u64::from(key.first().copied().unwrap_or(1)).max(1);
            (PipeBuildResult::Ok, vk::Pipeline::from_raw(raw))
        });

        let mut pa = PipeAsync::new(PipeOptions::from_mode(PipeMode::Async, true), true, builder);
        assert!(pa.is_async());
        assert!(!pa.is_hybrid());

        let recipes = vec![
            PipelineRecipe {
                key_hash: 10,
                key_bytes: vec![1, 2],
                vsh_hash: 0,
                vsh_tokens: Vec::new(),
            },
            PipelineRecipe {
                key_hash: 20,
                key_bytes: vec![2, 3],
                vsh_hash: 0,
                vsh_tokens: Vec::new(),
            },
        ];
        let built = pa.prebuild(&recipes, 16);
        assert_eq!(built.len(), 2);
        assert_eq!(pa.progress(), (0, 0));

        assert!(pa.queue(PipeJob {
            hash: 99,
            key_bytes: vec![7],
            vsh_hash: 0,
            vsh_tokens: Vec::new(),
        }));
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let done = loop {
            if let Some(d) = pa.take_done() {
                break d;
            }
            assert!(std::time::Instant::now() < deadline, "worker timed out");
            thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(done.hash, 99);
        assert_eq!(done.result, PipeBuildResult::Ok);
        assert_eq!(done.pipeline.as_raw(), 7);
        assert!(done.recipe.is_some());
        assert_eq!(pa.inflight(), 0);

        pa.shutdown();
    }

    #[test]
    fn hybrid_without_interpreters_falls_back_to_async() {
        let builder: PipeBuildFn =
            Arc::new(|_, _, _| (PipeBuildResult::Failed, vk::Pipeline::null()));
        let pa = PipeAsync::new(PipeOptions::from_mode(PipeMode::Hybrid, false), false, builder);
        assert_eq!(pa.mode(), PipeMode::Async);
        assert!(pa.is_async());
        assert!(!pa.is_hybrid());
    }
}
